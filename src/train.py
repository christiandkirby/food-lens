"""Fine-tune ResNet-50 on Food-101.

Plan (fill in):
  - torchvision resnet50(weights=IMAGENET1K_V2); replace model.fc with Linear(2048, 101).
  - Data: data.make_loader(splits["train"], data.train_transform(), shuffle=True)
    and data.eval_transform() for val/test.
  - AdamW + cosine LR schedule with warmup; label smoothing in CrossEntropyLoss.
  - Mixed precision (torch.autocast + GradScaler); log train/val loss + accuracy per epoch
    to $PROJECT_WORK/results/train_log.csv for the training-curve plot.
  - Early stopping / keep best checkpoint by val accuracy -> $PROJECT_WORK/checkpoints/.
  - Weight decay + label smoothing + early stopping = regularization item.
  - At the end, save test-set probabilities for the ensemble.
  - Debug first with a small subset (e.g. --subset 0.1 --epochs 1), then the full run.

Run:  sbatch slurm/train.sbatch python src/train.py --epochs 4
"""
