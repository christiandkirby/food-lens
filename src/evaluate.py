"""Compare all models, build the ensemble, and produce the analysis figures for the README.

(Written with help from Claude, an LLM. The ensemble function was written by me. See ATTRIBUTION.md.)

Inputs (written by clip_probe.py and train.py into outputs/):
  results/clip_results.json, results/resnet50_results.json
  results/clip_probe_test_probs.npy, results/resnet50_test_probs.npy, results/test_labels.npy
  checkpoints/resnet50_best.pt
  results/resnet50_train_log.csv

Outputs (small, committed to git as evidence) go to docs/:
  results.md                 comparison table, confidence-threshold table, most-confused pairs
  figures/training_curves.png
  figures/confidence_coverage.png
  figures/confused_pairs.png, figures/failure_examples.png
  figures/gradcam.png

Runs fine on the login node (CPU only, a few minutes):
  python src/evaluate.py                          # uses the resnet50 run
  python src/evaluate.py --resnet-tag resnet50_e8  # uses a different train.py run (its --tag)
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

import data

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("PROJECT_WORK", ROOT / "outputs"))
RES_DIR, CKPT_DIR = OUT_DIR / "results", OUT_DIR / "checkpoints"
DOCS, FIGS = ROOT / "docs", ROOT / "docs" / "figures"

# Food-101 paper (Bossard et al., ECCV 2014), best reported top-1 accuracy (Random Forest
# Discriminative Components). VERIFY this number in the paper before citing it.
PAPER_BASELINE_TOP1 = 0.5076

# CLIP paper (Radford et al., ICML 2021), ViT-B/16 on Food-101: Table 11 (zero-shot) and
# Table 10 (linear probe). Used for the reproduction comparison.
CLIP_PAPER = {"zero_shot": 0.892, "linear_probe": 0.928}


def ensemble_probs(prob_list, weights=None):
    """Combine several models' predicted probabilities into one prediction.

    Args:
        prob_list: list of numpy arrays, each shape (num_images, num_classes); row i of each
                   array is one model's probability distribution for image i.
        weights:   optional list of floats, one per model. None means weight them equally.

    Returns:
        numpy array of shape (num_images, num_classes) whose rows still sum to 1.

    """
    prob_array = np.stack(prob_list, axis=0)
    if weights is None:
        return np.mean(prob_array, axis=0)
    else:
        weighted_probs = np.zeros_like(prob_list[0])
        for prob, weight in zip(prob_list, weights):
            weighted_probs += prob * weight
        return weighted_probs / sum(weights)


# ---------------------------------------------------------------------------------------
def metrics(probs, labels):
    probs_t, labels_t = torch.as_tensor(probs), torch.as_tensor(labels)
    top5 = probs_t.topk(5, dim=1).indices
    pred = top5[:, 0]
    return {
        "top1": (pred == labels_t).float().mean().item(),
        "top5": (top5 == labels_t[:, None]).any(dim=1).float().mean().item(),
        "macro_f1": f1_score(labels, pred.numpy(), average="macro"),
    }


def comparison_table(clip_res, resnet_res, ens_metrics):
    rows = [
        ("Published baseline: Bossard et al. 2014 (RFDC)", {"top1": PAPER_BASELINE_TOP1}, None),
        ("CLIP zero-shot, single prompt", clip_res["zero_shot_single_prompt"]["test"], None),
        ("CLIP zero-shot, prompt ensemble", clip_res["zero_shot_prompt_ensemble"]["test"], None),
        ("CLIP linear probe", clip_res["linear_probe"]["test"],
         clip_res["linear_probe"].get("inference_ms_per_image_gpu")),
        ("ResNet-50 fine-tuned", resnet_res["test"], resnet_res.get("inference_ms_per_image_gpu")),
        ("Ensemble (CLIP probe + ResNet-50)", ens_metrics, None),
    ]
    lines = ["| Model | Top-1 | Top-5 | Macro-F1 | GPU inference (ms/img) |", "|---|---|---|---|---|"]
    for name, m, ms in rows:
        fmt = lambda k: f"{100 * m[k]:.2f}%" if k in m else "–"
        lines.append(f"| {name} | {fmt('top1')} | {fmt('top5')} | {fmt('macro_f1')} | "
                     f"{f'{ms:.1f}' if ms else '–'} |")
    return "\n".join(lines)


def confidence_analysis(probs, labels):
    """Accuracy vs. coverage when the app only auto-logs predictions above a confidence threshold."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    rows = []
    for t in [0.0, 0.3, 0.5, 0.7, 0.8, 0.9]:
        keep = conf >= t
        rows.append({"threshold": t, "coverage": keep.mean(),
                     "accuracy_when_logged": (pred[keep] == labels[keep]).mean() if keep.any() else float("nan")})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["coverage"] * 100, df["accuracy_when_logged"] * 100, marker="o")
    for _, r in df.iterrows():
        ax.annotate(f"t={r.threshold:g}", (r.coverage * 100, r.accuracy_when_logged * 100),
                    textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xlabel("Photos auto-logged (%)")
    ax.set_ylabel("Accuracy of auto-logged photos (%)")
    ax.set_title("Confidence threshold: coverage vs. accuracy (ensemble)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "confidence_coverage.png", dpi=150)
    plt.close(fig)
    return df


def confused_pairs(probs, labels, class_names, k=10):
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(labels, pred, labels=range(len(class_names)))
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm, axis=None)[::-1][:k]
    pairs = [(class_names[i], class_names[j], int(cm[i, j])) for i, j in zip(*np.unravel_index(flat, cm.shape))]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [f"{data.pretty_name(t)} → {data.pretty_name(p)}" for t, p, _ in pairs][::-1]
    ax.barh(names, [c for *_, c in pairs][::-1])
    ax.set_xlabel("Test images misclassified (out of 250 per class)")
    ax.set_title("Most-confused dish pairs (true → predicted), ensemble")
    fig.tight_layout()
    fig.savefig(FIGS / "confused_pairs.png", dpi=150)
    plt.close(fig)
    return pairs


def per_class_accuracy(probs, labels, class_names):
    pred = probs.argmax(axis=1)
    acc = [(pred[labels == c] == c).mean() for c in range(len(class_names))]
    return pd.DataFrame({"dish": class_names, "accuracy": acc}).sort_values("accuracy")


def failure_examples(probs, labels, class_names, test_ds, pairs, n=8):
    """Show real test images from the most-confused pairs."""
    pred, conf = probs.argmax(axis=1), probs.max(axis=1)
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    picks = []
    for true_name, pred_name, _ in pairs:
        t, p = name_to_idx[true_name], name_to_idx[pred_name]
        idx = np.where((labels == t) & (pred == p))[0]
        if len(idx):
            picks.append(int(idx[np.argmax(conf[idx])]))  # the most confidently wrong example
        if len(picks) == n:
            break
    fig, axes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 6.5))
    for ax, i in zip(axes.flat, picks):
        ax.imshow(test_ds[i]["image"].convert("RGB"))
        ax.set_title(f"true: {data.pretty_name(class_names[labels[i]])}\n"
                     f"pred: {data.pretty_name(class_names[pred[i]])} ({conf[i]:.0%})", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    fig.suptitle("Confident mistakes from the most-confused pairs", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "failure_examples.png", dpi=130)
    plt.close(fig)


def reproduction_table(clip_res):
    ours = {"zero_shot": clip_res["zero_shot_prompt_ensemble"]["test"]["top1"],
            "linear_probe": clip_res["linear_probe"]["test"]["top1"]}
    lines = ["| CLIP ViT-B/16 on Food-101 | Paper (Radford et al. 2021) | This project | Difference |",
             "|---|---|---|---|"]
    for key, name in [("zero_shot", "Zero-shot (Table 11)"), ("linear_probe", "Linear probe (Table 10)")]:
        lines.append(f"| {name} | {100 * CLIP_PAPER[key]:.1f}% | {100 * ours[key]:.2f}% | "
                     f"{100 * (ours[key] - CLIP_PAPER[key]):+.2f} pts |")
    return "\n".join(lines)


def training_curves(tag):
    log = pd.read_csv(RES_DIR / f"{tag}_train_log.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(log.epoch, log.train_loss, marker="o", label="train")
    a1.plot(log.epoch, log.val_loss, marker="o", label="val")
    a1.set_title("Loss")
    a2.plot(log.epoch, log.train_acc * 100, marker="o", label="train (augmented)")
    a2.plot(log.epoch, log.val_acc * 100, marker="o", label="val")
    a2.set_title("Accuracy (%)")
    for a in (a1, a2):
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle("ResNet-50 fine-tuning on Food-101")
    fig.tight_layout()
    fig.savefig(FIGS / "training_curves.png", dpi=150)
    plt.close(fig)


def gradcam_figure(test_ds, probs, labels, class_names, tag, n=8):
    """Grad-CAM heatmaps from the fine-tuned ResNet-50: where in the photo it looked."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from torchvision.models import resnet50

    model = resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(CKPT_DIR / f"{tag}_best.pt", map_location="cpu", weights_only=False)["model"])
    model.eval()

    pred = probs.argmax(axis=1)
    rng = np.random.default_rng(data.SEED)
    right = rng.choice(np.where(pred == labels)[0], n // 2, replace=False)
    wrong = rng.choice(np.where(pred != labels)[0], n // 2, replace=False)
    tf = data.eval_transform()
    mean, std = np.array(data.IMAGENET_MEAN), np.array(data.IMAGENET_STD)

    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6))
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        for col, i in enumerate(np.concatenate([right, wrong])):
            x = tf(test_ds[int(i)]["image"].convert("RGB")).unsqueeze(0)
            heat = cam(input_tensor=x, targets=None)[0]  # targets=None: explain the top prediction
            img = np.clip(x[0].permute(1, 2, 0).numpy() * std + mean, 0, 1)
            axes[0, col].imshow(img)
            axes[0, col].set_title(("✓ " if col < n // 2 else "✗ ") +
                                   f"true: {data.pretty_name(class_names[labels[i]])}", fontsize=8)
            axes[1, col].imshow(show_cam_on_image(img.astype(np.float32), heat, use_rgb=True))
            axes[1, col].set_title(f"pred: {data.pretty_name(class_names[pred[i]])}", fontsize=8)
            for r in (0, 1):
                axes[r, col].axis("off")
    fig.suptitle("Grad-CAM (ResNet-50): left half correct, right half mistakes", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "gradcam.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resnet-tag", default="resnet50", help="the --tag of the train.py run to use")
    tag = parser.parse_args().resnet_tag

    FIGS.mkdir(parents=True, exist_ok=True)
    clip_res = json.load(open(RES_DIR / "clip_results.json"))
    resnet_res = json.load(open(RES_DIR / f"{tag}_results.json"))
    clip_probs = np.load(RES_DIR / "clip_probe_test_probs.npy")
    resnet_probs = np.load(RES_DIR / f"{tag}_test_probs.npy")
    labels = np.load(RES_DIR / "test_labels.npy")
    assert clip_probs.shape == resnet_probs.shape == (len(labels), clip_probs.shape[1])

    splits, class_names = data.load_splits()
    test_ds = splits["test"]
    assert np.array_equal(np.array(test_ds["label"]), labels), "test set order mismatch"

    ens = ensemble_probs([clip_probs, resnet_probs])
    assert np.allclose(ens.sum(axis=1), 1, atol=1e-4), "ensemble rows must sum to 1"
    ens_m = metrics(ens, labels)

    print("1. Comparison table")
    table = comparison_table(clip_res, resnet_res, ens_m)
    print(table)
    repro = reproduction_table(clip_res)
    print(repro)

    print("2. Confidence threshold analysis")
    conf_df = confidence_analysis(ens, labels)
    print(conf_df.to_string(index=False))

    print("3. Error analysis")
    pairs = confused_pairs(ens, labels, class_names)
    worst = per_class_accuracy(ens, labels, class_names).head(10)
    failure_examples(ens, labels, class_names, test_ds, pairs)

    print("4. Training curves")
    training_curves(tag)

    print("5. Grad-CAM (CPU, ~1 min)")
    gradcam_figure(test_ds, resnet_probs, labels, class_names, tag)

    with open(DOCS / "results.md", "w") as f:
        f.write("# Results (generated by src/evaluate.py)\n\n## Test-set comparison (25,250 images)\n\n")
        f.write(table + "\n\n## Reproducing the CLIP paper\n\n" + repro)
        f.write("\n\n## Confidence threshold (ensemble)\n\n")
        f.write(conf_df.to_markdown(index=False, floatfmt=".3f") + "\n\n## Most-confused pairs (true → predicted)\n\n")
        f.write("\n".join(f"- {data.pretty_name(t)} → {data.pretty_name(p)}: {c}" for t, p, c in pairs))
        f.write("\n\n## Lowest per-class accuracy\n\n")
        f.write(worst.assign(dish=worst.dish.map(data.pretty_name)).to_markdown(index=False, floatfmt=".3f") + "\n")
    print(f"Wrote {DOCS / 'results.md'} and figures in {FIGS}")


if __name__ == "__main__":
    main()
