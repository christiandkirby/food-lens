# Setup

## Option A: run the app locally (CPU is fine)

```bash
git clone https://github.com/christiandkirby/food-lens.git
cd food-lens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The trained weights aren't committed to git (they're large). Put these two files in `models/`:
- `models/clip_probe.pt` (CLIP linear probe, ~200 KB)
- `models/resnet50_best.pt` (fine-tuned ResNet-50, ~95 MB)

They're produced by the training steps in Option B (copy them from `outputs/checkpoints/`, using
`resnet50_e8_best.pt` for the 8-epoch model). Then:
```bash
python app/app.py        # open the printed http://127.0.0.1:7860 link
```
On a remote machine (e.g. over VS Code Remote-SSH), VS Code forwards port 7860 automatically; click
"Open in Browser". Over plain SSH: `ssh -L 7860:localhost:7860 <user>@<host>`, then open
http://127.0.0.1:7860 on your own computer.

Optional: set `USDA_API_KEY` (free at https://fdc.nal.usda.gov/api-key-signup) for nutrition lookups;
without it the app uses USDA's rate-limited `DEMO_KEY`.

## Option B: reproduce training (Duke CS cluster, Slurm + GPU)

These are the exact steps used for this project, on the Duke Computer Science cluster
(`login.cs.duke.edu`, `compsci-gpu` partition). Large files live in `/usr/xtmp/$USER`.

1. **Clone and create the environment** (on a login node):
   ```bash
   mkdir -p /usr/xtmp/$USER && cd /usr/xtmp/$USER
   git clone https://github.com/christiandkirby/food-lens.git && cd food-lens
   python3 -m venv /usr/xtmp/$USER/venv
   source /usr/xtmp/$USER/venv/bin/activate
   pip install -r requirements.txt
   export HF_HOME=/usr/xtmp/$USER/hf_cache
   ```
   If your GPU is an older card (e.g. Tesla P100) and PyTorch warns that it isn't supported, reinstall
   the CUDA 12.6 build: `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126`

2. **Download Food-101 and the pretrained weights** (~5 GB, one time):
   ```bash
   python scripts/download.py
   python src/data.py          # prints the split sizes: 68,175 / 7,575 / 25,250
   ```

3. **Train** (each command runs as a GPU batch job; output goes to `logs/`):
   ```bash
   sbatch slurm/train.sbatch python src/clip_probe.py                          # ~20 min
   sbatch slurm/train.sbatch python src/train.py --epochs 8 --tag resnet50_e8  # ~35 min
   ```

4. **Evaluate and make the figures** (CPU is fine; writes `docs/results.md` and `docs/figures/`):
   ```bash
   python src/evaluate.py --resnet-tag resnet50_e8
   ```

On another Slurm cluster, change `--partition` in `slurm/train.sbatch`. Without Slurm, run the same
`python src/...` commands directly on a machine with a GPU.

## Data
Food-101 (Bossard et al., 2014; 101 classes, 75,750 train / 25,250 test images) is downloaded by
`scripts/download.py` from the Hugging Face Hub (`ethz/food101`) and is not committed to this repo.
Splits are documented in `src/data.py`.
