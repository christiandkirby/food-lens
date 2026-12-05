# FoodLens: One-Tap Meal Logging from a Photo

> **Project goal:** Make food logging take one tap instead of manual searching: identify a dish from a single photo accurately enough, and transparently enough, that a user can trust the logged result.

## What it Does

FoodLens lets you log a meal by taking a photo of it. It recognizes the dish (out of 101 common foods, from pizza to pad thai), tells you how confident it is, shows which part of the photo it based its decision on, and looks up the dish's nutrition so the meal can be logged in one tap. When it isn't confident, it shows its top three guesses and lets you pick, instead of logging something wrong.

## Quick Start

```bash
git clone https://github.com/christiandkirby/food-lens.git && cd food-lens
pip install -r requirements.txt
python app/app.py            # launches the web demo locally (needs models/, see SETUP.md)
```
Live demo: TODO (Hugging Face Spaces link)

## Video Links

- Demo video (3–5 min, non-technical): TODO
- Technical walkthrough (5–10 min): TODO

## Evaluation

All numbers are on the official Food-101 test set (25,250 hand-checked images, 250 per dish) and come from `src/clip_probe.py`, `src/train.py` and `src/evaluate.py` (full output in [`docs/results.md`](docs/results.md)).

### Main results

| Model | Top-1 | Top-5 | Macro-F1 | GPU inference (ms/img) |
|---|---|---|---|---|
| Published baseline: Bossard et al. 2014 (Random Forest Discriminative Components) | 50.76% | – | – | – |
| CLIP zero-shot, single prompt | 86.57% | 98.15% | 86.24% | – |
| CLIP zero-shot, prompt ensemble | 88.57% | 98.61% | 88.52% | – |
| CLIP linear probe | 92.32% | 99.11% | 92.32% | 12.0 |
| ResNet-50 fine-tuned (3 epochs) | 85.67% | 97.11% | 85.60% | 5.0 |
| **Ensemble (CLIP probe + ResNet-50)** | **92.65%** | 99.01% | **92.64%** | – |

The ensemble beats the original Food-101 paper's 50.76% by about 42 points.

### Reproducing the CLIP paper

| CLIP ViT-B/16 on Food-101 | Paper (Radford et al. 2021) | This project | Difference |
|---|---|---|---|
| Zero-shot (Table 11) | 89.2% | 88.57% | −0.63 pts |
| Linear probe (Table 10) | 92.8% | 92.32% | −0.48 pts |

Both results reproduce the paper to within one point. Likely sources of the small gap: my probe trains on 90% of the training set (the other 10% is my validation split), the paper fit its probe with L-BFGS logistic regression while mine is a linear layer trained with AdamW, and my prompt templates differ from theirs.

### Trusting the prediction: confidence threshold

The app only logs a meal automatically when the ensemble's confidence is at least 0.7; otherwise it asks the user to choose from its top 3 (top-5 accuracy is 99%).

| Auto-log when confidence ≥ | Photos auto-logged | Accuracy of auto-logged photos |
|---|---|---|
| 0 (always) | 100% | 92.6% |
| 0.5 | 87.3% | 97.5% |
| **0.7 (used in the app)** | **73.3%** | **99.1%** |
| 0.9 | 46.7% | 99.8% |

![Coverage vs. accuracy](docs/figures/confidence_coverage.png)

### Model iterations

1. **Zero-shot, single prompt → prompt ensemble (+2.0 pts, 86.57% → 88.57%).** A single prompt ("a photo of {food}.") gave one noisy text embedding per dish. Averaging the text embeddings of 8 phrasings ("a close-up photo of …", "a bowl of …", …) gave a sturdier class representation.
2. **Zero-shot → linear probe (+3.75 pts, 88.57% → 92.32%).** Zero-shot uses no Food-101 training images. Training a single linear layer on CLIP's frozen image embeddings let the model learn from 68,175 labeled photos. I tuned the L2 penalty (weight decay) over 4 values on the validation split; on a 2,000-image subset the probe was *worse* than zero-shot (81.7%), which showed it needs the full training set.
3. **ResNet-50: 3 epochs → 8 epochs.** Validation accuracy was still climbing at epoch 3 (67.4% → 78.5% → 81.3%), so I retrained for 8 epochs. TODO: result.
4. **Single model → ensemble (+0.33 pts).** Averaging the CLIP probe's and ResNet-50's probabilities slightly beat the probe alone. The gain is small because the ResNet is much weaker; a stronger ResNet (iteration 3) should make the ensemble matter more.

![Training curves](docs/figures/training_curves.png)

Validation accuracy is *lower* than test accuracy because the Food-101 training images (where my validation split comes from) were intentionally left uncleaned and contain some wrong labels, while the test images were manually reviewed.

### Error analysis

<!-- TODO (Christian): rewrite in your own words. Drafted from what you explained in our chat. -->
![Most-confused pairs](docs/figures/confused_pairs.png)
![Confident mistakes](docs/figures/failure_examples.png)

The mistakes fall into four groups:

1. **Labels that overlap.** Steak is often predicted as filet mignon. Filet mignon is a specific cut of steak, so one label is really a special case of the other. For meal logging this kind of mistake is cheap, since the nutrition is similar.
2. **Dishes you can't tell apart from a photo.** Ice cream and frozen yogurt look almost identical even to people; what separates them (ingredients, taste) isn't in the pixels.
3. **Dishes that share a look.** Creamy, beige dishes get mixed up: shrimp and grits → hummus, hummus → clam chowder. The model leans heavily on color and texture.
4. **Missing or misleading cues** (see Grad-CAM below).

### Explainability (Grad-CAM)

![Grad-CAM](docs/figures/gradcam.png)

Grad-CAM highlights the regions of the photo that drove the ResNet-50's prediction. On the mistakes:
- **Shrimp and grits → hummus:** the heat is on the grits, the creamy beige part, not the shrimp that defines the dish (the model locked onto the dominant region).
- **Hummus → clam chowder:** the heat is on the edge between the plate and the hummus, not the food itself. The model used the bowl-like rim as a shortcut, since chowder is usually served in a bowl.
- **Mussels → gnocchi:** the shells aren't visible, so the model fell back on the shape and color of the pieces, which look like gnocchi.

### Out-of-distribution test (my own meal photos)
TODO: accuracy on N of my own phone photos vs. the test set, with examples.

## Design Decisions

- **Why a CLIP linear probe:** it was the most accurate single model (92.3%) and the cheapest to train. CLIP stays frozen, so I computed each image's embedding once and fit the probe on cached embeddings in under a minute, versus about 15 minutes of GPU training for 3 epochs of ResNet-50.
- **Why also fine-tune a ResNet-50:** it gives the ensemble a second, differently trained model (a CNN fine-tuned end-to-end vs. a frozen vision transformer with a linear head), and its convolutional layers make Grad-CAM explanations possible.
- **Why an ensemble + confidence threshold:** a wrongly logged meal is worse than asking the user. The threshold of 0.7 auto-logs about 3 in 4 photos at 99.1% accuracy and sends the rest to a top-3 choice.
- **Accuracy vs. latency:** on a GPU the CLIP probe takes 12.0 ms per image and ResNet-50 takes 5.0 ms. Running both costs about 17 ms, over three times the faster model alone, for a small accuracy gain; for a meal logger that waits for a photo upload anyway, the extra milliseconds are worth it.

## Limitations

- **Portion size:** FoodLens identifies the dish but doesn't measure how much is on the plate, so nutrition is shown per 100 g from USDA FoodData Central, not for your actual portion.
- **Only as specific as its labels:** Food-101 has one "pizza" class, so it can't tell pepperoni from margherita, and dishes outside the 101 classes get forced into the closest one.

## Repository Structure

```
src/        data loading, CLIP probe, ResNet-50 training, evaluation + ensemble
app/        Gradio web app
scripts/    data and pretrained-model download
slurm/      Duke CS cluster GPU job script
outputs/    results JSON / training logs (weights not committed)
models/     model weights used by the app (not committed; see SETUP.md)
docs/       results table and figures used in this README
notebooks/, data/, videos/   required by the course structure
```

## Related Work

- L. Bossard, M. Guillaumin, L. Van Gool. *Food-101 – Mining Discriminative Components with Random Forests.* ECCV 2014.
- A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021. arXiv:2103.00020.
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
