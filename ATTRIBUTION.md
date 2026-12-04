# Attribution

## Dataset
- **Food-101** (Bossard et al., ECCV 2014), loaded from the Hugging Face Hub (`ethz/food101`). 101 food classes, 75,750 training and 25,250 test images.
- **My own meal photos** for out-of-distribution testing, taken by me.

## Pretrained models
- **CLIP ViT-B/16** (`openai/clip-vit-base-patch16`), OpenAI, via Hugging Face Transformers.
- **ResNet-50** ImageNet weights (`IMAGENET1K_V2`), via torchvision.

## Libraries
PyTorch, torchvision, Hugging Face Transformers and Datasets, scikit-learn, Gradio, pytorch-grad-cam. See `requirements.txt`.

## AI development tools

<!-- Graded (3 pts): what was generated, what was modified, and what you had to debug, fix, or rework.
     Keep this log updated AS YOU GO. Also mark AI-assisted code with a comment in the file itself. -->

I used Claude (Anthropic) during development. Summary of use:

| File / component | What the AI generated | What I modified | What I debugged / fixed / reworked |
|---|---|---|---|
| Repo scaffold, README/SETUP/ATTRIBUTION templates | Folder structure and section headings | | |
| `scripts/dcc_setup.sh`, `scripts/download.py`, `slurm/*.sbatch` | Cluster setup, download, and job scripts | | |
| `src/data.py` | Data loading, splits, transforms | | |
| `app/app.py` | Gradio interface, logging, error handling, caching | | |
| `src/clip_probe.py`, `src/train.py` | | | |

## Other sources
<!-- Tutorials, blog posts, Stack Overflow answers, etc. -->
