# Attribution

## Dataset
- **Food-101**: L. Bossard, M. Guillaumin, L. Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014. Loaded from the Hugging Face Hub (`ethz/food101`): 101 classes, 75,750 training and 25,250 test images.
- **My own meal photos**, taken by me, for the out-of-distribution test.

## Pretrained models
- **CLIP ViT-B/16** (`openai/clip-vit-base-patch16`): A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. Used via Hugging Face Transformers. The paper's Food-101 numbers (Tables 10 and 11) are the reference for my reproduction.
- **ResNet-50** with ImageNet weights (`IMAGENET1K_V2`) from torchvision: K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.

## Libraries and services
PyTorch, torchvision, Hugging Face Transformers and Datasets, scikit-learn, NumPy, pandas, Matplotlib, pytorch-grad-cam (Grad-CAM, Selvaraju et al., ICCV 2017), Gradio, pillow-heif, tabulate. Nutrition data from **USDA FoodData Central** (API). Training ran on the **Duke Computer Science cluster**.

## AI development tools

I used **Claude (Anthropic)** as a coding assistant throughout this project. Generated code is marked with a "(Written with help from Claude, an LLM.)" note at the top of each file.

### What Claude generated
| Component | What was generated |
|---|---|
| Repo scaffold, README/SETUP/ATTRIBUTION drafts | Folder structure, section templates, and first drafts of the docs from my results |
| `src/data.py` | Food-101 loading, stratified 90/10 train/val split, transforms and DataLoader helpers |
| `src/clip_probe.py` | CLIP embedding extraction and caching, zero-shot (single prompt + prompt ensemble), linear probe with weight-decay tuning |
| `src/train.py` | ResNet-50 fine-tuning script (AdamW, label smoothing, warm-up + cosine schedule, mixed precision, gradient clipping, early stopping, resume) |
| `src/evaluate.py` | Comparison/reproduction tables, confidence-threshold analysis, confusion analysis, failure examples, training curves, Grad-CAM figure (everything except the ensemble function) |
| `app/app.py` | Gradio app: inference, Grad-CAM overlay, USDA lookup, input validation, logging, caching, rate limiting, low-confidence picker, UI |
| `scripts/download.py`, `slurm/train.sbatch` | Data/model download and cluster job script |
| Video scripts | First drafts of the demo and technical walkthrough scripts, which I edited and recorded |

### What I wrote or decided myself
- **The ensemble** (`ensemble_probs` in `src/evaluate.py`): I wrote the averaging and weighted-averaging logic from hints, without generated code.
- **The error analysis and Grad-CAM interpretation**: I studied the confused-pairs and Grad-CAM figures and identified the failure types (overlapping labels like steak vs. filet mignon, dishes that share a look, misleading cues like the pita wedges and the plate edge). Claude helped organize and word them for the README.
- **Project direction**: choosing the problem (one-photo meal logging), confirming that the ML task is dish recognition with nutrition as a lookup, deciding to retrain the ResNet for 8 epochs after seeing validation accuracy still rising, and testing the app with my own photos.

### What had to be debugged, fixed, or reworked
| Problem | What happened | Fix |
|---|---|---|
| GPU not supported | The default PyTorch wheel had no kernels for the cluster's Tesla P100 GPU (CUDA capability 6.0) | Reinstalled PyTorch built for CUDA 12.6 |
| DataLoader crash on Python 3.14 | Python 3.14 starts DataLoader workers with "forkserver", which couldn't pickle the transform (a nested function) | Rewrote the transform as a picklable class (`_ApplyTransform` in `src/data.py`) |
| Transformers version change | Newer Transformers returns an output object from `get_image_features` instead of a tensor | Added a helper that handles both (`as_embedding` / `clip_embedding`) |
| Scripts written for the wrong cluster | Setup and job scripts were first written for the Duke Compute Cluster, where I had no account | Moved to the Duke CS cluster; rewrote the job script and SETUP.md, removed the unused scripts |
| Low-confidence picker did nothing | **I found** that in "Not sure" mode the app told users to pick a dish, but the top-3 display wasn't clickable, so nothing changed | Added a clickable choice (plus "None of these") that updates the nutrition and logs the user's correction |
| iPhone photos rejected | **I found** that HEIC photos from my phone couldn't be opened | Added HEIC support (`pillow-heif`) |
| Interactive GPU session timed out | My first 2-hour interactive session expired mid-run | Switched training to Slurm batch jobs |

## Other sources
<!-- Add any tutorials, videos, or posts you used. -->
