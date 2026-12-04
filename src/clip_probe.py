"""CLIP zero-shot baselines and linear probe on Food-101.

(Written with help from Claude, an LLM. See ATTRIBUTION.md.)

Steps (each step's accuracy is a documented "model iteration"):
  1. Extract CLIP ViT-B/16 image embeddings for train/val/test once and cache them.
  2. Zero-shot, single prompt ("a photo of {food}.").
  3. Zero-shot, prompt ensemble (average text embeddings over several templates).
  4. Linear probe: multinomial logistic regression (one linear layer + softmax) trained on the
     frozen image embeddings with an L2 penalty; the penalty strength is tuned on the val split.

Usage:
  python src/clip_probe.py --subset 2000   # quick smoke test (~1-2 min)
  python src/clip_probe.py                 # full run
Outputs go to outputs/ (embeddings, probe weights, test probabilities, results JSON).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor

import data

CLIP_NAME = "openai/clip-vit-base-patch16"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

PROMPT_TEMPLATES = [
    "a photo of {}, a type of food.",
    "a photo of {}.",
    "a close-up photo of {}.",
    "a photo of a plate of {}.",
    "a photo of a bowl of {}.",
    "a top-down photo of {}.",
    "a blurry photo of {}.",
    "a restaurant photo of {}.",
]

OUT_DIR = Path(os.environ.get("PROJECT_WORK", Path(__file__).resolve().parent.parent / "outputs"))
EMB_DIR, CKPT_DIR, RES_DIR = OUT_DIR / "embeddings", OUT_DIR / "checkpoints", OUT_DIR / "results"


def as_embedding(out):
    """get_image/text_features returns a tensor in transformers 4.x and an output object
    (projected embedding in .pooler_output) in 5.x; handle both."""
    return out if torch.is_tensor(out) else out.pooler_output


def clip_transform():
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def metrics(probs, labels):
    """Top-1, top-5 and macro-F1 from an (N, C) array of scores."""
    probs, labels = torch.as_tensor(probs), torch.as_tensor(labels)
    top5 = probs.topk(5, dim=1).indices
    pred = top5[:, 0]
    return {
        "top1": (pred == labels).float().mean().item(),
        "top5": (top5 == labels[:, None]).any(dim=1).float().mean().item(),
        "macro_f1": f1_score(labels.numpy(), pred.numpy(), average="macro"),
    }


@torch.no_grad()
def extract_image_embeddings(model, dataset, device, batch_size=256):
    loader = DataLoader(
        data.with_transform(dataset, clip_transform()),
        batch_size=batch_size, num_workers=data.DEFAULT_WORKERS, pin_memory=True,
    )
    feats, labels = [], []
    start = time.time()
    for i, batch in enumerate(loader):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            emb = as_embedding(model.get_image_features(pixel_values=batch["pixel_values"].to(device, non_blocking=True)))
        feats.append(F.normalize(emb.float(), dim=-1).cpu())
        labels.append(batch["label"])
        if i % 20 == 0:
            print(f"    batch {i}/{len(loader)}  ({time.time() - start:.0f}s)", flush=True)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def cached_embeddings(model, splits, device, tag):
    out = {}
    for split, ds in splits.items():
        path = EMB_DIR / f"{split}{tag}.npz"
        if path.exists():
            print(f"  {split}: loading cached embeddings from {path}")
            f = np.load(path)
            out[split] = (f["feats"], f["labels"])
        else:
            print(f"  {split}: extracting {len(ds):,} image embeddings")
            feats, labels = extract_image_embeddings(model, ds, device)
            np.savez(path, feats=feats, labels=labels)
            out[split] = (feats, labels)
    return out


@torch.no_grad()
def text_classifier(model, processor, class_names, templates, device):
    """One embedding per class: the normalized mean of its prompt embeddings."""
    weights = []
    for name in class_names:
        prompts = [t.format(data.pretty_name(name)) for t in templates]
        tokens = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        emb = F.normalize(as_embedding(model.get_text_features(**tokens)).float(), dim=-1)
        weights.append(F.normalize(emb.mean(dim=0), dim=0))
    return torch.stack(weights).cpu()  # (num_classes, dim)


def zero_shot_probs(feats, text_weights, logit_scale=100.0):
    logits = logit_scale * torch.as_tensor(feats) @ text_weights.T
    return logits.softmax(dim=1).numpy()


def train_probe(x_train, y_train, num_classes, weight_decay, device, epochs=100, batch_size=4096, lr=1e-3):
    """Multinomial logistic regression on frozen embeddings, trained on the GPU."""
    x = torch.as_tensor(x_train, device=device)
    y = torch.as_tensor(y_train, device=device, dtype=torch.long)
    probe = torch.nn.Linear(x.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device="cpu").manual_seed(data.SEED)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(batch_size):
            idx = idx.to(device)
            # Features are unit-length, so scale them up to give the probe usable logit ranges.
            loss = F.cross_entropy(probe(x[idx] * 10.0), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return probe


@torch.no_grad()
def probe_probs(probe, feats, device):
    return probe(torch.as_tensor(feats, device=device) * 10.0).softmax(dim=1).cpu().numpy()


def subsample(ds, n):
    return ds.shuffle(seed=data.SEED).select(range(min(n, len(ds))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=0, help="use only N images per split (smoke test)")
    args = parser.parse_args()

    for d in (EMB_DIR, CKPT_DIR, RES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    splits, class_names = data.load_splits()
    tag = ""
    if args.subset:
        splits = {k: subsample(v, args.subset) for k, v in splits.items()}
        tag = f"_subset{args.subset}"
    print({k: len(v) for k, v in splits.items()})

    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_NAME)

    print("1. Image embeddings")
    emb = cached_embeddings(model, splits, device, tag)
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = emb["train"], emb["val"], emb["test"]

    results = {}

    print("2. Zero-shot, single prompt")
    tw_single = text_classifier(model, processor, class_names, ["a photo of {}."], device)
    results["zero_shot_single_prompt"] = {
        "val": metrics(zero_shot_probs(x_val, tw_single), y_val),
        "test": metrics(zero_shot_probs(x_te, tw_single), y_te),
    }
    print("   ", results["zero_shot_single_prompt"]["test"])

    print("3. Zero-shot, prompt ensemble")
    tw_ens = text_classifier(model, processor, class_names, PROMPT_TEMPLATES, device)
    results["zero_shot_prompt_ensemble"] = {
        "val": metrics(zero_shot_probs(x_val, tw_ens), y_val),
        "test": metrics(zero_shot_probs(x_te, tw_ens), y_te),
    }
    print("   ", results["zero_shot_prompt_ensemble"]["test"])

    print("4. Linear probe: tuning the L2 penalty (weight decay) on val")
    tuning = {}
    for wd in [0.0, 1e-4, 1e-3, 1e-2]:
        probe = train_probe(x_tr, y_tr, len(class_names), wd, device)
        tuning[str(wd)] = metrics(probe_probs(probe, x_val, device), y_val)
        print(f"    weight_decay={wd:g}: val {tuning[str(wd)]}")
    best_wd = float(max(tuning, key=lambda k: tuning[k]["top1"]))
    print(f"   best weight_decay = {best_wd:g}")

    probe = train_probe(x_tr, y_tr, len(class_names), best_wd, device)
    test_probs = probe_probs(probe, x_te, device)
    results["linear_probe"] = {
        "best_weight_decay": best_wd,
        "tuning_val": tuning,
        "test": metrics(test_probs, y_te),
    }
    print("   ", results["linear_probe"]["test"])

    # Inference speed of the deployed path (image encoder + probe), batch size 1.
    if device.type == "cuda":
        x1 = torch.randn(1, 3, 224, 224, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(10):
                model.get_image_features(pixel_values=x1)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(50):
                probe(F.normalize(as_embedding(model.get_image_features(pixel_values=x1)).float(), dim=-1) * 10.0)
            torch.cuda.synchronize()
        results["linear_probe"]["inference_ms_per_image_gpu"] = (time.time() - t0) / 50 * 1000

    torch.save({"state_dict": probe.state_dict(), "class_names": class_names, "clip_name": CLIP_NAME},
               CKPT_DIR / f"clip_probe{tag}.pt")
    np.save(RES_DIR / f"clip_probe_test_probs{tag}.npy", test_probs)
    np.save(RES_DIR / f"test_labels{tag}.npy", y_te)
    with open(RES_DIR / f"clip_results{tag}.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nTest-set summary (top-1 / top-5 / macro-F1):")
    for name, key in [("Zero-shot, single prompt", "zero_shot_single_prompt"),
                      ("Zero-shot, prompt ensemble", "zero_shot_prompt_ensemble"),
                      ("Linear probe", "linear_probe")]:
        m = results[key]["test"]
        print(f"  {name:28s} {m['top1']:.4f} / {m['top5']:.4f} / {m['macro_f1']:.4f}")
    print(f"Saved results to {RES_DIR}")


if __name__ == "__main__":
    main()
