"""FoodLens web app: photo -> dish (CLIP probe + ResNet-50 ensemble) -> nutrition, with Grad-CAM.

(Written with help from Claude, an LLM. See ATTRIBUTION.md.)

How a prediction works:
  1. The photo goes through two models: CLIP ViT-B/16 (frozen) + our linear probe, and our
     fine-tuned ResNet-50. Their probabilities are averaged (the ensemble from src/evaluate.py).
  2. If the top dish's confidence is >= CONFIDENCE_THRESHOLD, the meal is "auto-logged";
     otherwise the user picks the right dish from the top 3 (or "None of these"), and the
     nutrition updates to their choice. (The threshold comes from the coverage/accuracy
     analysis in docs/results.md.) Confirmations/corrections are logged as user feedback.
  3. Nutrition per 100 g for the dish is looked up from USDA FoodData Central.
  4. A Grad-CAM heatmap shows which part of the photo drove the ResNet-50's prediction.

Production considerations (rubric): input validation + error handling, logging (with latency),
caching (repeat images and nutrition lookups), and per-session rate limiting.

Run locally:   python app/app.py
Needs:  clip_probe.pt and resnet50_best.pt in models/ (copied from outputs/checkpoints/). On a
        Hugging Face Space, app.py and models/ sit side by side at the top level; both layouts work.
Optional:  USDA_API_KEY environment variable (free at https://fdc.nal.usda.gov/api-key-signup);
           falls back to the public DEMO_KEY, which is rate-limited.
"""

import hashlib
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from collections import OrderedDict, defaultdict, deque
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pillow_heif import register_heif_opener
from torchvision import transforms
from torchvision.models import resnet50
from transformers import CLIPModel

APP_DIR = Path(__file__).resolve().parent
# Repo layout: app/app.py + models/ one level up. Hugging Face Space layout: app.py + models/ together.
_default_models = APP_DIR / "models" if (APP_DIR / "models").exists() else APP_DIR.parent / "models"
MODEL_DIR = Path(os.environ.get("FOODLENS_MODEL_DIR", _default_models))
EXAMPLES_DIR = APP_DIR / "examples"
CLIP_NAME = "openai/clip-vit-base-patch16"
CONFIDENCE_THRESHOLD = 0.7      # ~73% of test photos auto-logged at ~99% accuracy (docs/results.md)
MAX_UPLOAD_MB = 10
MIN_SIDE_PX = 64
RATE_LIMIT = (10, 60)           # at most 10 predictions per 60 seconds per session
USDA_KEY = os.environ.get("USDA_API_KEY", "DEMO_KEY")
NONE_OF_THESE = "None of these"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(APP_DIR / "foodlens.log")],
)
log = logging.getLogger("foodlens")
register_heif_opener()  # lets PIL (and Gradio) open iPhone HEIC photos

# ---------------------------------------------------------------------------- models
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIP_TF = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
RESNET_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_models():
    probe_ckpt = torch.load(MODEL_DIR / "clip_probe.pt", map_location="cpu", weights_only=False)
    class_names = probe_ckpt["class_names"]
    clip = CLIPModel.from_pretrained(probe_ckpt.get("clip_name", CLIP_NAME)).to(DEVICE).eval()
    probe = torch.nn.Linear(probe_ckpt["state_dict"]["weight"].shape[1], len(class_names))
    probe.load_state_dict(probe_ckpt["state_dict"])
    probe.to(DEVICE).eval()

    resnet = resnet50(weights=None)
    resnet.fc = torch.nn.Linear(resnet.fc.in_features, len(class_names))
    resnet.load_state_dict(torch.load(MODEL_DIR / "resnet50_best.pt", map_location="cpu",
                                      weights_only=False)["model"])
    resnet.to(DEVICE).eval()
    log.info("Models loaded on %s (%d classes)", DEVICE, len(class_names))
    return class_names, clip, probe, resnet


CLASS_NAMES, CLIP, PROBE, RESNET = load_models()


def pretty(name):
    return name.replace("_", " ")


def clip_embedding(out):
    """transformers 4.x returns a tensor, 5.x an output object with .pooler_output."""
    return out if torch.is_tensor(out) else out.pooler_output


@torch.no_grad()
def predict_probs(img):
    clip_x = CLIP_TF(img).unsqueeze(0).to(DEVICE)
    emb = F.normalize(clip_embedding(CLIP.get_image_features(pixel_values=clip_x)).float(), dim=-1)
    p_clip = PROBE(emb * 10.0).softmax(dim=1)          # same scaling as in src/clip_probe.py
    p_resnet = RESNET(RESNET_TF(img).unsqueeze(0).to(DEVICE)).softmax(dim=1)
    return ((p_clip + p_resnet) / 2).squeeze(0).cpu().numpy()  # equal-weight ensemble


def gradcam_overlay(img, class_idx):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    x = RESNET_TF(img).unsqueeze(0).to(DEVICE)
    with GradCAM(model=RESNET, target_layers=[RESNET.layer4[-1]]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(class_idx))])[0]
    rgb = np.clip(x[0].cpu().permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
    return show_cam_on_image(rgb.astype(np.float32), heat, use_rgb=True)


# ---------------------------------------------------------------------------- nutrition
_nutrition_cache = {}  # dish -> nutrition; only successful lookups are cached


def nutrition_for(dish):
    """Per-100 g nutrition from USDA FoodData Central (survey foods = prepared dishes)."""
    if dish in _nutrition_cache:
        return _nutrition_cache[dish]
    params = urllib.parse.urlencode({"query": dish, "dataType": "Survey (FNDDS)",
                                     "pageSize": 1, "api_key": USDA_KEY},
                                    quote_via=urllib.parse.quote)  # spaces as %20, not "+"
    try:
        with urllib.request.urlopen(f"https://api.nal.usda.gov/fdc/v1/foods/search?{params}", timeout=8) as r:
            foods = json.load(r).get("foods", [])
    except Exception as e:  # network down, rate-limited, etc.: the prediction still works
        log.warning("USDA lookup failed for %r: %s", dish, e)
        return None
    if not foods:
        return None
    wanted = {"Energy": "Calories (kcal)", "Protein": "Protein (g)",
              "Carbohydrate, by difference": "Carbs (g)", "Total lipid (fat)": "Fat (g)"}
    values = {"USDA match": foods[0].get("description", dish)}
    for n in foods[0].get("foodNutrients", []):
        label = wanted.get(n.get("nutrientName"))
        if label and (label != "Calories (kcal)" or n.get("unitName", "").upper() == "KCAL"):
            values[label] = round(n.get("value", 0), 1)
    _nutrition_cache[dish] = values
    return values


NUTRITION_UNAVAILABLE = {"note": "Nutrition lookup unavailable right now; the dish prediction still works."}


def nutrition_card(values):
    """Format the nutrition dict as a small Markdown card."""
    if "note" in values:
        return f"_{values['note']}_"
    rows = [f"| {k.split(' (')[0]} | {v} {k.split('(')[1].rstrip(')') if '(' in k else ''} |"
            for k, v in values.items() if k != "USDA match"]
    return ("#### Nutrition per 100 g\n| | |\n|---|---|\n" + "\n".join(rows) +
            f"\n\n<sub>USDA FoodData Central match: {values.get('USDA match', 'n/a')}</sub>")


# ---------------------------------------------------------------------------- production bits
_cache = OrderedDict()          # image hash -> (probs, heatmap)
_CACHE_SIZE = 128
_requests = defaultdict(deque)  # session id -> recent request times


def rate_limited(session_id):
    limit, window = RATE_LIMIT
    now, q = time.time(), _requests[session_id]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


def validate(img_path):
    if img_path is None:
        raise gr.Error("Please upload a photo of your meal.")
    if os.path.getsize(img_path) > MAX_UPLOAD_MB * 1024 * 1024:
        raise gr.Error(f"That file is over {MAX_UPLOAD_MB} MB. Please upload a smaller photo.")
    try:
        img = Image.open(img_path)
        img.load()
    except Exception:
        raise gr.Error("That file isn't an image we can read. Try a JPG or PNG.")
    img = img.convert("RGB")
    if min(img.size) < MIN_SIDE_PX:
        raise gr.Error(f"That image is too small ({img.size[0]}x{img.size[1]}). Please use a clearer photo.")
    return img


def to_displayable(img_path):
    """Browsers can't show iPhone HEIC photos, so convert them to JPEG on upload for the preview."""
    if not img_path or Path(img_path).suffix.lower() not in {".heic", ".heif"}:
        return img_path
    try:
        out = str(Path(img_path).with_suffix(".jpg"))
        Image.open(img_path).convert("RGB").save(out, quality=92)
        return out
    except Exception:
        log.exception("HEIC conversion failed")
        return img_path


def analyze(img_path, request: gr.Request):
    start = time.time()
    session = getattr(request, "session_hash", None) or "local"
    if rate_limited(session):
        log.warning("rate limit hit session=%s", session)
        raise gr.Error("Too many photos too quickly. Please wait a minute and try again.")

    img = validate(img_path)
    key = hashlib.sha256(img.tobytes()).hexdigest()
    cached = key in _cache
    if cached:
        _cache.move_to_end(key)
        probs, heat = _cache[key]
    else:
        try:
            probs = predict_probs(img)
            heat = gradcam_overlay(img, int(probs.argmax()))
        except Exception:
            log.exception("prediction failed")
            raise gr.Error("Something went wrong analyzing that photo. Please try another one.")
        _cache[key] = (probs, heat)
        if len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)

    top3 = probs.argsort()[::-1][:3]
    best, conf = CLASS_NAMES[top3[0]], float(probs[top3[0]])
    labels = {pretty(CLASS_NAMES[i]): float(probs[i]) for i in top3}
    options = {pretty(CLASS_NAMES[i]).title(): CLASS_NAMES[i] for i in top3}  # display name -> class

    if conf >= CONFIDENCE_THRESHOLD:
        verdict = f"### ✅ Logged: **{pretty(best).title()}**  ({conf:.0%} confident)"
        nutrition = nutrition_for(pretty(best)) or NUTRITION_UNAVAILABLE
        picker = gr.update(visible=False, choices=[], value=None)
    else:
        verdict = (f"### 🤔 Not sure ({conf:.0%} confident). Which one is it?\n"
                   "Pick the right dish below to log it.")
        nutrition = {"note": "Pick a dish to see its nutrition."}
        picker = gr.update(visible=True, choices=list(options) + [NONE_OF_THESE], value=None)

    log.info("prediction session=%s dish=%s conf=%.3f cached=%s latency_ms=%.0f",
             session, best, conf, cached, (time.time() - start) * 1000)
    state = {"predicted": best, "options": options}
    return verdict, labels, nutrition_card(nutrition), heat, picker, state


def confirm(choice, state, request: gr.Request):
    """The user picked a dish (or 'None of these') after a low-confidence prediction."""
    if not choice or not state:
        return gr.update(), gr.update()
    session = getattr(request, "session_hash", None) or "local"
    if choice == NONE_OF_THESE:
        log.info("feedback session=%s predicted=%s user_choice=none", session, state["predicted"])
        return ("### ❌ Not logged\nThat dish isn't one of the 101 FoodLens knows yet.",
                nutrition_card({"note": "No nutrition logged."}))
    dish = state["options"][choice]
    log.info("feedback session=%s predicted=%s user_choice=%s corrected=%s",
             session, state["predicted"], dish, dish != state["predicted"])
    return (f"### ✅ Logged: **{choice}**  (you confirmed)",
            nutrition_card(nutrition_for(pretty(dish)) or NUTRITION_UNAVAILABLE))


# ---------------------------------------------------------------------------- UI
CSS = """
#title {text-align: center; margin-bottom: 0}
#subtitle {text-align: center; color: #666; margin-top: 4px}
#verdict h3 {margin: 0.2em 0}
"""

with gr.Blocks(title="FoodLens", theme=gr.themes.Soft(primary_hue="emerald"), css=CSS) as demo:
    gr.Markdown("# 🍽️ FoodLens", elem_id="title")
    gr.Markdown("Snap a photo of your meal and log it in one tap. FoodLens recognizes 101 common dishes "
                "and asks you when it isn't sure.", elem_id="subtitle")
    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            photo = gr.Image(type="filepath", label="Your meal", height=320,
                             sources=["upload", "webcam", "clipboard"])
            go = gr.Button("Analyze my meal", variant="primary", size="lg")
            examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*")
                              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}) if EXAMPLES_DIR.exists() else []
            if examples:
                gr.Examples(examples=examples, inputs=photo, label="Try an example")
        with gr.Column(scale=1):
            verdict = gr.Markdown("### 👈 Upload a photo to get started", elem_id="verdict")
            picker = gr.Radio(label="Pick the right dish", visible=False)
            nutrition = gr.Markdown()
            with gr.Accordion("Why this answer?", open=True):
                top = gr.Label(num_top_classes=3, label="Top guesses")
                heatmap = gr.Image(label="What the model looked at (red = most important)", height=260)
    gr.Markdown("<sub>Nutrition is per 100 g from USDA FoodData Central, not your exact portion. "
                "Models: CLIP ViT-B/16 linear probe + fine-tuned ResNet-50 ensemble, trained on Food-101.</sub>")

    state = gr.State()
    photo.upload(to_displayable, inputs=photo, outputs=photo)
    go.click(analyze, inputs=photo, outputs=[verdict, top, nutrition, heatmap, picker, state],
             concurrency_limit=2)
    picker.change(confirm, inputs=[picker, state], outputs=[verdict, nutrition])

if __name__ == "__main__":
    demo.queue(max_size=20).launch()
