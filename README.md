# FoodLens: One-Tap Meal Logging from a Photo

> **Project goal:** Make food logging take one tap instead of manual searching: identify a dish from a single photo accurately enough, and transparently enough, that a user can trust the logged result.

## What it Does

<!-- ONE paragraph, non-technical. (Graded: Following Directions) -->
TODO: FoodLens takes a photo of a meal and identifies the dish among 101 common foods, shows its confidence and which part of the photo it used, and returns nutrition information so the meal can be logged in one tap. When it is unsure, it shows its top three guesses instead of logging something wrong.

## Quick Start

<!-- Concise steps to run the project. Full details live in SETUP.md. -->
```bash
git clone https://github.com/<you>/food-lens.git && cd food-lens
pip install -r requirements.txt
python app/app.py            # launches the web demo locally
```
Live demo: TODO (Hugging Face Spaces link)

## Video Links

- Demo video (3–5 min, non-technical): TODO
- Technical walkthrough (5–10 min): TODO

## Evaluation

<!-- Fill in from results. Every number here should trace to a notebook or script. -->

### Main results (Food-101 test set, 25,250 images)

| Model | Top-1 | Top-5 | Macro-F1 | Inference (ms/img) |
|---|---|---|---|---|
| Published baseline: Bossard et al. 2014 (Random Forest Discriminative Components) | TODO (verify in paper) | – | – | – |
| CLIP zero-shot (single prompt) | | | | |
| CLIP zero-shot (prompt ensemble) | | | | |
| CLIP linear probe | | | | |
| ResNet-50 fine-tuned | | | | |
| Ensemble (CLIP probe + ResNet-50) | | | | |

### Model iterations
<!-- What you tried -> what you measured -> what you changed -> how it improved -->
1. TODO
2. TODO

### Error analysis
TODO: most-confused class pairs, example failures, why the model fails.

### Explainability (Grad-CAM)
TODO: figure + discussion.

### Out-of-distribution test (my own meal photos)
TODO: accuracy on N phone photos vs. test set, examples.

## Design Decisions

<!-- Graded: design choices explicitly justified; tradeoff decision with evidence. -->
- **Why CLIP linear probe:** TODO (accuracy vs. training cost)
- **Why also a fine-tuned CNN:** TODO (Grad-CAM, model diversity for the ensemble)
- **Why an ensemble + confidence threshold:** a wrongly logged meal is worse than asking the user.
- **Accuracy vs. latency tradeoff:** TODO (with the inference-time numbers above)

## Repository Structure

```
src/        model, data, training, and evaluation code
app/        Gradio web app
scripts/    environment setup and data/model download
slurm/      Duke Compute Cluster job scripts
notebooks/  analysis notebooks (results, figures)
models/     saved model weights (not committed; see SETUP.md)
data/       dataset location (not committed; see SETUP.md)
docs/       figures used in this README
videos/     video files or links
```

## Related Work

- L. Bossard, M. Guillaumin, L. Van Gool. *Food-101 – Mining Discriminative Components with Random Forests.* ECCV 2014.
- A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021.
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- R. Selvaraju et al. *Grad-CAM.* ICCV 2017.
