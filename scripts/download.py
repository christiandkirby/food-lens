"""Download Food-101 and pre-cache the pretrained models (into $HF_HOME).

(Written with help from Claude, an LLM.)

Run once (see SETUP.md):   python scripts/download.py
After this, training jobs read everything from the local cache and need no internet.
"""

import os
import time

from datasets import load_dataset
from torchvision.models import ResNet50_Weights, resnet50
from transformers import CLIPModel, CLIPProcessor

CLIP_NAME = "openai/clip-vit-base-patch16"


def main():
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        raise SystemExit("HF_HOME is not set. Run `export HF_HOME=/usr/xtmp/$USER/hf_cache` first (see SETUP.md).")
    print(f"Caching into HF_HOME={hf_home}, TORCH_HOME={os.environ.get('TORCH_HOME')}")

    t0 = time.time()
    print("Downloading Food-101 (~5 GB)...")
    ds = load_dataset("ethz/food101")
    print(ds)
    print(f"  {len(ds['train'].features['label'].names)} classes, "
          f"{len(ds['train'])} train / {len(ds['validation'])} test images "
          f"({time.time() - t0:.0f}s)")

    print(f"Caching {CLIP_NAME}...")
    CLIPModel.from_pretrained(CLIP_NAME)
    CLIPProcessor.from_pretrained(CLIP_NAME)

    print("Caching ResNet-50 ImageNet weights...")
    resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    print(f"All downloads finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
