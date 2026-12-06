# FoodLens: One-Tap Meal Logging from a Photo

> **Project goal:** Make food logging take one tap instead of manual searching: identify a dish from a single photo accurately enough, and transparently enough, that a user can trust the logged result.

## What it Does

FoodLens lets you log a meal by taking a photo of it. It recognizes the dish (out of 101 common foods, from pizza to pad thai), tells you how confident it is, shows which part of the photo it based its decision on, and looks up the dish's nutrition so the meal can be logged in one tap. When it isn't confident, it shows its top three guesses and lets you pick, instead of logging something wrong.

## Quick Start

```bash
git clone https://github.com/christiandkirby/food-lens.git && cd food-lens
pip install -r requirements.txt
python app/app.py            # launches the web app at http://127.0.0.1:7860 (needs models/, see SETUP.md)
```
The app runs locally (CPU is fine). It isn't publicly hosted: Hugging Face Spaces now requires a paid plan for Gradio apps, so the demo video shows the app running instead.

## Video Links

- Demo video (3–5 min, non-technical): https://drive.google.com/file/d/17tcRi_RoARWnnrgIYgaRIziHAnp1EZdZ/view?usp=sharing
- Technical walkthrough (5–10 min): https://drive.google.com/file/d/1QcM77URTy64M9jh8AfjSFLsqPdA5T6fA/view?usp=sharing 

## Evaluation

All numbers are on the official Food-101 test set (25,250 hand-checked images, 250 per dish) and come from `src/clip_probe.py`, `src/train.py` and `src/evaluate.py` (full output in [`docs/results.md`](docs/results.md)).

### Main results

| Model | Top-1 | Top-5 | Macro-F1 | GPU inference (ms/img) |
|---|---|---|---|---|
| Published baseline: Bossard et al. 2014 (Random Forest Discriminative Components) | 50.76% | – | – | – |
| CLIP zero-shot, single prompt | 86.57% | 98.15% | 86.24% | – |
| CLIP zero-shot, prompt ensemble | 88.57% | 98.61% | 88.52% | – |
| CLIP linear probe | 92.32% | 99.11% | 92.32% | 12.0 |
| ResNet-50 fine-tuned (8 epochs) | 87.33% | 97.50% | 87.31% | 5.4 |
| **Ensemble (CLIP probe + ResNet-50)** | **92.93%** | 99.08% | **92.93%** | – |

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
| 0 (always) | 100% | 92.9% |
| 0.5 | 88.9% | 97.4% |
| **0.7 (used in the app)** | **76.8%** | **99.1%** |
| 0.9 | 51.1% | 99.8% |

![Coverage vs. accuracy](docs/figures/confidence_coverage.png)

### Model iterations

1. **Zero-shot, single prompt → prompt ensemble (+2.0 pts, 86.57% → 88.57%).** A single prompt ("a photo of {food}.") gave one noisy text embedding per dish. Averaging the text embeddings of 8 phrasings ("a close-up photo of …", "a bowl of …", …) gave a sturdier class representation.
2. **Zero-shot → linear probe (+3.75 pts, 88.57% → 92.32%).** Zero-shot uses no Food-101 training images. Training a single linear layer on CLIP's frozen image embeddings let the model learn from 68,175 labeled photos. I tuned the L2 penalty (weight decay) over 4 values on the validation split; on a 2,000-image subset the probe was *worse* than zero-shot (81.7%), which showed it needs the full training set.
3. **ResNet-50: 3 epochs → 8 epochs (+1.66 pts, 85.67% → 87.33%).** Validation accuracy was still climbing at epoch 3 (67.4% → 78.5% → 81.3%), so the model was under-trained, not overfitting. Retraining for 8 epochs improved test accuracy.
4. **Single model → ensemble.** Averaging the CLIP probe's and ResNet-50's probabilities beat the probe alone. With the 3-epoch ResNet the gain was +0.33 pts (92.65%); with the stronger 8-epoch ResNet it doubled to +0.61 pts (92.93%), which shows the ensemble benefits from a better second model.

![Training curves (8-epoch run)](docs/figures/training_curves.png)

Validation accuracy is *lower* than test accuracy because the Food-101 training images (where my validation split comes from) were intentionally left uncleaned and contain some wrong labels, while the test images were manually reviewed.

### Error analysis

![Most-confused pairs](docs/figures/confused_pairs.png)
![Confident mistakes](docs/figures/failure_examples.png)

The ensemble's mistakes fall into four groups:

1. **Labels that overlap: the steak family.** Five of the ten most-confused pairs involve steak, filet mignon, prime rib or pork chop. Steak → filet mignon alone accounts for 42 of the 250 steak test photos (17%). These are all "a piece of cooked meat on a plate," and filet mignon and prime rib *are* kinds of steak, so the labels aren't truly separate. The confusion runs both ways, but the model leans toward filet mignon (steak → filet mignon 42 times vs. filet mignon → steak 22 times). For meal logging this is a relatively cheap mistake, since these cuts are nutritionally similar.
2. **Same preparation, different ingredient.** Tuna tartare and beef tartare are confused in both directions (18 and 15 photos). Both are raw, finely diced and molded into the same neat shape; almost the only visual clue is color (red beef vs. pinkish tuna), which lighting can wash out.
3. **Dishes that share a look.** Chocolate desserts blur together: chocolate mousse → chocolate cake (17), chocolate cake → chocolate mousse (14), tiramisu → chocolate mousse (12). They're all dark brown, smooth or layered, served as a slice or in a glass. The model leans heavily on color and texture.
4. **Misleading cues,** which Grad-CAM makes visible (below).

Most of these confusions go in **both directions**, which suggests the classes genuinely look alike rather than the model having a one-off blind spot.

### Explainability (Grad-CAM)

![Grad-CAM](docs/figures/gradcam.png)

Grad-CAM highlights the regions of the photo that drove the ResNet-50's prediction (left half: correct predictions; right half: mistakes).

**Mistakes:**
- **Hummus → chicken quesadilla:** the heat is mostly on the grilled pita wedges in the corner, barely on the hummus. Triangular wedges with char marks look like quesadilla slices, so the model judged the dish by its side item.
- **Risotto → paella:** the heat is on the whole prawn and the orange, saffron-colored rice, which are paella's signature features. A person might call this dish paella too.
- **Dumplings → cupcakes:** the heat is on the pleated top of a dumpling. Round, white and ridged on top, it resembles a cupcake liner or frosting swirl (the "shared look" problem again).
- **Pho → ramen:** the heat is on the noodles and broth, the right part of the photo, but both dishes are noodle soups in a bowl and the real differences (rice vs. wheat noodles, broth style) are subtle.

**Correct predictions:**
- **Shrimp and grits ✓:** the 3-epoch model had confused this dish with hummus while focusing on the grits. The 8-epoch model gets it right, and its attention is on the **shrimp**, the part that defines the dish. Longer training improved *what the model looks at*, not just its accuracy.
- **Risotto ✓:** correct, but the heat sits mostly in the bottom corner, off the main mound of rice. A right answer for a questionable reason, which Grad-CAM catches and accuracy alone wouldn't.
- **Beef tartare ✓, chicken curry ✓:** the heat is on the food itself, as it should be.

### Out-of-distribution test (my own meal photos)

I ran 10 of my own phone photos through the app: 6 dishes that are among the 101 classes and 4 that aren't. These photos look nothing like the curated Food-101 test set (different lighting, angles, plates, and real-life clutter).

| Photo | One of the 101? | Top guess (confidence) | App result |
|---|---|---|---|
| Pizza | Yes | Pizza (92%) | ✅ Logged correctly |
| Ramen | Yes | Ramen (82%) | ✅ Logged correctly |
| Tacos | Yes | Tacos (93%) | ✅ Logged correctly |
| French toast | Yes | French toast (79%) | ✅ Logged correctly |
| Macaroni and cheese | Yes | Macaroni and cheese (50%) | 🤔 Not sure (top guess was right) |
| Steak | Yes | Filet mignon (35%) | 🤔 Not sure |
| Snow crab legs | No | French fries (30%) | 🤔 Not sure |
| Chipotle burrito bowl | No | Tacos (93%) | ❌ Logged incorrectly |
| Chicken alfredo | No | Spaghetti carbonara (84%) | ❌ Logged incorrectly |
| Takis (chips) | No | French fries (92%) | ❌ Logged incorrectly |

**Dishes in the 101 (6 photos):** the top guess was right for 5 of 6, and the app never logged a wrong dish. It auto-logged 4 photos, all correctly, and asked about the other 2. The steak → filet mignon miss is the same confusion that tops the test-set error analysis.

**Dishes outside the 101 (4 photos):** this is the clear weakness. Only the snow crab legs got a low score. The other three were logged *confidently and wrongly*, each as the closest-looking known dish: a burrito bowl became tacos, chicken alfredo (a creamy pasta) became spaghetti carbonara, and Takis (rolled, orange, fried) became french fries. The model has to choose one of its 101 dishes, and its confidence measures how much an image resembles one of them, not whether the dish is one of them at all. So the confidence threshold catches uncertainty *between known dishes*, but not dishes the model has never seen.

**What would fix it (future work):** add an "other / not in my list" option the model can actually predict, or use CLIP's text-image similarity to flag photos that don't strongly match any of the 101 dish descriptions before logging.

## Design Decisions

- **Why a CLIP linear probe:** it was the most accurate single model (92.3%) and the cheapest to train. CLIP stays frozen, so I computed each image's embedding once and fit the probe on cached embeddings in under a minute, versus about 15 minutes of GPU training for 3 epochs of ResNet-50.
- **Why also fine-tune a ResNet-50:** it gives the ensemble a second, differently trained model (a CNN fine-tuned end-to-end vs. a frozen vision transformer with a linear head), and its convolutional layers make Grad-CAM explanations possible.
- **Why an ensemble + confidence threshold:** a wrongly logged meal is worse than asking the user. The threshold of 0.7 auto-logs about 3 in 4 photos (76.8%) at 99.1% accuracy and sends the rest to a top-3 choice.
- **Accuracy vs. latency:** on a GPU the CLIP probe takes 12.0 ms per image and ResNet-50 takes 5.4 ms. Running both costs about 17 ms, over three times the faster model alone, for a small accuracy gain; for a meal logger that waits for a photo upload anyway, the extra milliseconds are worth it.

## Limitations

- **Portion size:** FoodLens identifies the dish but doesn't measure how much is on the plate, so nutrition is shown per 100 g from USDA FoodData Central, not for your actual portion.
- **Only as specific as its labels:** Food-101 has one "pizza" class, so it can't tell pepperoni from margherita.
- **Unknown dishes:** dishes outside the 101 classes get forced into the closest one, sometimes with high confidence (3 of my 4 out-of-list photos were logged wrongly; see the out-of-distribution test).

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
