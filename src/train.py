"""Fine-tune ResNet-50 on Food-101.

(Written with help from Claude, an LLM. See ATTRIBUTION.md.)

Recipe:
  - ImageNet-pretrained ResNet-50 (torchvision IMAGENET1K_V2) with a new 101-class head
  - Augmentation: random resized crop, flip, rotation, color jitter (src/data.py)
  - AdamW (L2-style weight decay) + label smoothing + early stopping on val accuracy
  - Linear warm-up then cosine learning-rate schedule
  - Mixed-precision (fp16) training with gradient clipping
  - Logs train/val loss + accuracy per epoch for training curves; keeps the best checkpoint

Usage (on a GPU node):
  python src/train.py --subset 0.05 --epochs 1      # quick debug run (~2-3 min)
  python src/train.py --epochs 4                     # full run
  python src/train.py --epochs 4 --resume            # continue after an interruption
  python src/train.py --freeze-backbone --tag frozen  # ablation: train only the head
"""

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torchvision.models import ResNet50_Weights, resnet50

import data

OUT_DIR = Path(os.environ.get("PROJECT_WORK", Path(__file__).resolve().parent.parent / "outputs"))
CKPT_DIR, RES_DIR = OUT_DIR / "checkpoints", OUT_DIR / "results"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--patience", type=int, default=2, help="early stopping: epochs without val improvement")
    p.add_argument("--freeze-backbone", action="store_true", help="train only the classifier head")
    p.add_argument("--subset", type=float, default=0.0, help="fraction of each split to use (debugging)")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    p.add_argument("--tag", default="resnet50", help="name used for checkpoint/result files")
    return p.parse_args()


def build_model(num_classes, freeze_backbone):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    return model


def warmup_cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    """Returns loss, accuracy, and the full probability matrix + labels."""
    model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []
    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        total_loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
        all_probs.append(logits.float().softmax(dim=1).cpu())
        all_labels.append(y.cpu())
    probs, labels = torch.cat(all_probs), torch.cat(all_labels)
    acc = (probs.argmax(dim=1) == labels).float().mean().item()
    return total_loss / len(labels), acc, probs, labels


def test_metrics(probs, labels):
    top5 = probs.topk(5, dim=1).indices
    pred = top5[:, 0]
    return {
        "top1": (pred == labels).float().mean().item(),
        "top5": (top5 == labels[:, None]).any(dim=1).float().mean().item(),
        "macro_f1": f1_score(labels.numpy(), pred.numpy(), average="macro"),
    }


def main():
    args = parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(data.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""), flush=True)

    splits, class_names = data.load_splits()
    if args.subset:
        splits = {k: v.shuffle(seed=data.SEED).select(range(max(1, int(len(v) * args.subset))))
                  for k, v in splits.items()}
        args.tag += f"_subset{args.subset:g}"
    print({k: len(v) for k, v in splits.items()}, flush=True)

    train_loader = data.make_loader(splits["train"], data.train_transform(), args.batch_size, shuffle=True)
    val_loader = data.make_loader(splits["val"], data.eval_transform(), args.batch_size * 2)
    test_loader = data.make_loader(splits["test"], data.eval_transform(), args.batch_size * 2)

    model = build_model(len(class_names), args.freeze_backbone).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, args.warmup_steps, total_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    last_path, best_path = CKPT_DIR / f"{args.tag}_last.pt", CKPT_DIR / f"{args.tag}_best.pt"
    log_path = RES_DIR / f"{args.tag}_train_log.csv"
    start_epoch, best_val, bad_epochs = 0, -1.0, 0
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_val, bad_epochs = ckpt["epoch"] + 1, ckpt["best_val"], ckpt["bad_epochs"]
        print(f"Resumed from epoch {start_epoch}", flush=True)
    elif not log_path.exists() or not args.resume:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        start, seen, loss_sum, correct = time.time(), 0, 0.0, 0
        for step, batch in enumerate(train_loader):
            x = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            seen += len(y)
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            if step % 100 == 0:
                rate = seen / (time.time() - start)
                print(f"  epoch {epoch + 1} step {step}/{len(train_loader)} loss {loss.item():.3f} "
                      f"({rate:.0f} img/s)", flush=True)

        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, use_amp)
        elapsed = time.time() - start
        row = [epoch + 1, loss_sum / seen, correct / seen, val_loss, val_acc,
               scheduler.get_last_lr()[0], round(elapsed)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"Epoch {epoch + 1}: train_loss {row[1]:.3f} train_acc {row[2]:.4f} | "
              f"val_loss {val_loss:.3f} val_acc {val_acc:.4f} | {elapsed / 60:.1f} min", flush=True)

        if val_acc > best_val:
            best_val, bad_epochs = val_acc, 0
            torch.save({"model": model.state_dict(), "class_names": class_names, "val_acc": val_acc}, best_path)
            print(f"  new best val acc, saved {best_path.name}", flush=True)
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_val": best_val, "bad_epochs": bad_epochs}, last_path)
        if bad_epochs >= args.patience:
            print(f"Early stopping: no val improvement for {args.patience} epochs", flush=True)
            break

    print("Evaluating the best checkpoint on the test set...", flush=True)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    _, _, test_probs, test_labels = evaluate(model, test_loader, device, use_amp)
    results = {"args": vars(args), "best_val_acc": best_val, "test": test_metrics(test_probs, test_labels)}

    if use_amp:  # inference speed at batch size 1
        model.eval()
        x1 = torch.randn(1, 3, 224, 224, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(10):
                model(x1)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(50):
                model(x1)
            torch.cuda.synchronize()
        results["inference_ms_per_image_gpu"] = (time.time() - t0) / 50 * 1000

    np.save(RES_DIR / f"{args.tag}_test_probs.npy", test_probs.numpy())
    with open(RES_DIR / f"{args.tag}_results.json", "w") as f:
        json.dump(results, f, indent=2)
    m = results["test"]
    print(f"TEST  top1 {m['top1']:.4f}  top5 {m['top5']:.4f}  macro-F1 {m['macro_f1']:.4f}", flush=True)
    print(f"Saved results to {RES_DIR}", flush=True)


if __name__ == "__main__":
    main()
