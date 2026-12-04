# Setup

## Option A: run the demo app locally (no GPU needed)

```bash
git clone https://github.com/<you>/food-lens.git
cd food-lens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app/app.py
```
The app downloads the trained model weights from the Hugging Face Hub on first run. (TODO: model repo link)

## Option B: reproduce training on the Duke Compute Cluster (DCC)

### 1. SSH access (one time)
1. Make an SSH key on your laptop if you don't have one: `ssh-keygen -t ed25519`
2. Add the public key (`cat ~/.ssh/id_ed25519.pub`) at https://idms-web.oit.duke.edu/portal → Advanced User Options → SSH Public Keys.
3. Test: `ssh <netid>@dcc-login.oit.duke.edu` (MFA prompt is expected).

### 2. Clone into /work and build the environment (one time, ~15 min)
Your home directory has a small quota, so the code, environment, dataset and checkpoints all go in `/work/<netid>`.
```bash
cd /work/$USER
git clone https://github.com/<you>/food-lens.git
cd food-lens
bash scripts/dcc_setup.sh
```

### 3. Download data and pretrained models (one time, as a job)
```bash
sbatch slurm/download.sbatch
squeue -u $USER                          # watch it
tail -f logs/foodlens-download-*.out     # see progress
```

### 4. Confirm you can get a GPU
```bash
sbatch slurm/gpu_check.sbatch
cat logs/foodlens-gpucheck-*.out         # should print "CUDA: True" and a GPU name
```
If it sits in the queue, check which GPU partitions you can use: `sinfo -s | grep -i gpu`. Edit `--partition` in the `slurm/*.sbatch` files to match.

### 5. Run experiments
Every new terminal session: `cd /work/$USER/food-lens && source scripts/env.sh`
```bash
sbatch slurm/train.sbatch python src/clip_probe.py
sbatch slurm/train.sbatch python src/train.py --epochs 4
```

### Optional: VS Code connected to a GPU node
Follow Duke's guide at https://dcc.duke.edu/dcc/vscode/ (Remote - SSH extension). It adds a `dcc-gpu` host to `~/.ssh/config` that starts a GPU job and connects VS Code to it. Use it for short interactive debugging; use `sbatch` for long training runs so they survive your laptop sleeping.

## Data
Food-101 (101 classes; 75,750 train / 25,250 test images) is downloaded by `scripts/download.py` from the Hugging Face Hub (`ethz/food101`) into `$HF_HOME`. It is not committed to this repo. Splits are documented in `src/data.py`.
