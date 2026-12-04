"""Food-101 loading, train/val/test splits, and image transforms.

(Written with help from Claude, an LLM.)

Splits (documented for the rubric):
  - train: 90% of the official Food-101 training set (68,175 images), stratified by class
  - val:   10% of the official training set (7,575 images), used for model selection
  - test:  the official Food-101 test set (25,250 images), touched only for final results
The split is seeded, so every script sees exactly the same images.
"""

import os

from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms

SEED = 42
VAL_FRACTION = 0.10

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_splits():
    """Return (DatasetDict with train/val/test, list of class names)."""
    raw = load_dataset("ethz/food101")  # reads from HF_HOME cache after download.py
    split = raw["train"].train_test_split(
        test_size=VAL_FRACTION, seed=SEED, stratify_by_column="label"
    )
    splits = {"train": split["train"], "val": split["test"], "test": raw["validation"]}
    class_names = raw["train"].features["label"].names
    return splits, class_names


def pretty_name(class_name):
    """'chicken_curry' -> 'chicken curry' (for prompts and the app)."""
    return class_name.replace("_", " ")


# Augmentation: random resized crop, horizontal flip, rotation, color jitter (4 techniques).
def train_transform(size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size=224):
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class _ApplyTransform:
    """Picklable wrapper (a class, not a nested function) so DataLoader workers can be
    started with Python 3.14's default 'forkserver' method."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, batch):
        return {
            "pixel_values": [self.transform(img.convert("RGB")) for img in batch["image"]],
            "label": batch["label"],
        }


def with_transform(dataset, transform):
    """Apply a torchvision transform lazily; returns items as {'pixel_values', 'label'}."""
    return dataset.with_transform(_ApplyTransform(transform))


def available_cpus():
    """CPUs allocated to this job (os.cpu_count() would report the whole machine)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 2


DEFAULT_WORKERS = min(8, available_cpus())


def make_loader(dataset, transform, batch_size=64, shuffle=False, num_workers=DEFAULT_WORKERS):
    return DataLoader(
        with_transform(dataset, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    # Quick check:  python src/data.py
    splits, names = load_splits()
    for name, ds in splits.items():
        print(f"{name:5s}: {len(ds):,} images")
    print(f"{len(names)} classes, e.g. {[pretty_name(n) for n in names[:5]]}")
    batch = next(iter(make_loader(splits["val"], eval_transform(), batch_size=8, num_workers=0)))
    print("batch:", tuple(batch["pixel_values"].shape), "labels:", batch["label"][:8].tolist())
