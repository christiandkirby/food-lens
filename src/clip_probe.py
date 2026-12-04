"""CLIP zero-shot baseline, prompt ensembling, and linear probe.

Plan (fill in; keep each step's accuracy for the README "Model iterations" section):
  1. Load CLIP (openai/clip-vit-base-patch16) and the splits from data.load_splits().
  2. Zero-shot, single prompt: text embeddings for "a photo of {food}", cosine similarity
     with image embeddings, argmax. -> record val/test top-1/top-5.
  3. Zero-shot, prompt ensemble: average text embeddings over several templates
     ("a photo of {}, a type of food.", "a close-up photo of {}.", ...). -> record.
  4. Extract image embeddings once for train/val/test and save to
     $PROJECT_WORK/embeddings/{split}.npz (features + labels). This is the slow part.
  5. Linear probe: sklearn LogisticRegression on train embeddings; tune C on val
     (try >= 3 values: this also covers the hyperparameter-tuning item). -> record test.
  6. Save test-set probabilities to $PROJECT_WORK/results/clip_probe_test_probs.npy
     for the ensemble, and the fitted probe (joblib) to $PROJECT_WORK/checkpoints/.

Run:  sbatch slurm/train.sbatch python src/clip_probe.py
"""
