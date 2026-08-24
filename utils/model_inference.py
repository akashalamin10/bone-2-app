"""
Bone Fracture Type Classification — Model Inference Module
==========================================================
Loads Swin-Tiny (primary) + DenseNet-121 + EfficientNet-B4 from
Hugging Face Hub, runs calibrated inference, optional ensemble,
and Grad-CAM for CNN backbones.

>>> EDIT THESE VALUES after uploading checkpoints to Hugging Face <<<
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ─────────────────────────────────────────────────────────────
# >>> EDIT HERE — your Hugging Face Hub repo id
# Example: "your-username/bone-fracture-type"
# ─────────────────────────────────────────────────────────────
HF_REPO_ID = "akash4529/bone-2"

# >>> EDIT HERE — filenames as uploaded to your HF Hub repo <<<
CKPT_FILENAMES = {
    "swin":   "best_swin_tiny.pth",
    "dense":  "best_densenet121.pth",
    "eff":    "best_efficientnet_b4.pth",
}

# Temperature scaling values from your calibration phase
TEMPERATURES = {
    "swin":  1.9486,
    "dense": 1.2278,
    "eff":   1.4967,
}

# Confidence threshold for selective classification / referral
# (from your Selective Classification phase — ~0.97 for Swin-Tiny)
REFERRAL_THRESHOLD = 0.90

NUM_CLASSES = 2
CLASS_NAMES = [
    "Comminuted Bone Fracture",
    "Simple Bone Fracture",
]

USING_REAL_MODELS = True   # Set False to force demo mode

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

DEVICE = torch.device("cpu")  # CPU-friendly for Streamlit Cloud / HF Spaces

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Model definition (must match training) ───────────────────────────────────
class GenericClassifier(nn.Module):
    def __init__(self, timm_name):
        super().__init__()
        self.backbone = timm.create_model(timm_name, pretrained=False, num_classes=0)
        in_feat = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_feat, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ── Transforms ───────────────────────────────────────────────────────────────
try:
    from torchvision import transforms
    TRANSFORM_224 = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    TRANSFORM_380 = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
except Exception:
    TRANSFORM_224 = None
    TRANSFORM_380 = None


def _download_ckpt(filename: str):
    """Download a single checkpoint from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    return path


def load_all_models():
    """
    Load Swin-Tiny, DenseNet-121, EfficientNet-B4.
    Returns dict of models or None if unavailable (demo mode).
    """
    if not USING_REAL_MODELS or not TIMM_AVAILABLE:
        return None

    if "YOUR_USERNAME" in HF_REPO_ID:
        # Placeholder not edited yet → demo mode
        return None

    try:
        models = {}

        # Swin-Tiny
        swin = GenericClassifier("swin_tiny_patch4_window7_224").to(DEVICE)
        path = _download_ckpt(CKPT_FILENAMES["swin"])
        swin.load_state_dict(torch.load(path, map_location=DEVICE))
        swin.eval()
        models["swin"] = swin

        # DenseNet-121
        dense = GenericClassifier("densenet121").to(DEVICE)
        path = _download_ckpt(CKPT_FILENAMES["dense"])
        dense.load_state_dict(torch.load(path, map_location=DEVICE))
        dense.eval()
        models["dense"] = dense

        # EfficientNet-B4
        eff = GenericClassifier("efficientnet_b4").to(DEVICE)
        path = _download_ckpt(CKPT_FILENAMES["eff"])
        eff.load_state_dict(torch.load(path, map_location=DEVICE))
        eff.eval()
        models["eff"] = eff

        return models
    except Exception as e:
        print(f"[model_inference] Failed to load models: {e}")
        return None


def _predict_single(model, image: Image.Image, transform, temperature: float):
    """Run single-model inference. Returns (probs_np, pred_idx, confidence)."""
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits / temperature, dim=1)[0].cpu().numpy()
    pred_idx = int(probs.argmax())
    confidence = float(probs[pred_idx])
    return probs, pred_idx, confidence


def run_inference(models, image: Image.Image):
    """
    Run all available models + soft-voting ensemble.

    Returns
    -------
    result : dict with keys
        pred_idx, pred_class, confidence,
        individual (dict of model → probs),
        ensemble_probs, is_referred, mode
    """
    if models is None:
        return mock_inference(image)

    individual = {}
    all_probs = []

    # Swin-Tiny (primary)
    if "swin" in models:
        probs, pred, conf = _predict_single(
            models["swin"], image, TRANSFORM_224, TEMPERATURES["swin"]
        )
        individual["Swin-Tiny"] = {"probs": probs, "pred": pred, "conf": conf}
        all_probs.append(probs)

    # DenseNet-121
    if "dense" in models:
        probs, pred, conf = _predict_single(
            models["dense"], image, TRANSFORM_224, TEMPERATURES["dense"]
        )
        individual["DenseNet-121"] = {"probs": probs, "pred": pred, "conf": conf}
        all_probs.append(probs)

    # EfficientNet-B4
    if "eff" in models:
        probs, pred, conf = _predict_single(
            models["eff"], image, TRANSFORM_380, TEMPERATURES["eff"]
        )
        individual["EfficientNet-B4"] = {"probs": probs, "pred": pred, "conf": conf}
        all_probs.append(probs)

    if not all_probs:
        return mock_inference(image)

    # Equal-weight soft voting ensemble
    ensemble_probs = np.mean(all_probs, axis=0)
    ensemble_probs = ensemble_probs / ensemble_probs.sum()
    pred_idx = int(ensemble_probs.argmax())
    confidence = float(ensemble_probs[pred_idx])

    # Prefer Swin-Tiny prediction if available and high-confidence
    if "Swin-Tiny" in individual and individual["Swin-Tiny"]["conf"] >= 0.90:
        pred_idx = individual["Swin-Tiny"]["pred"]
        confidence = individual["Swin-Tiny"]["conf"]
        # still keep ensemble_probs for display

    is_referred = confidence < REFERRAL_THRESHOLD

    return {
        "pred_idx": pred_idx,
        "pred_class": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "individual": individual,
        "ensemble_probs": ensemble_probs,
        "is_referred": is_referred,
        "mode": "live",
    }


def mock_inference(image: Image.Image):
    """Deterministic demo mode when real models are unavailable."""
    rng = np.random.default_rng(abs(hash(image.size)) % (2**31))
    # Bias toward realistic high-confidence prediction
    base = rng.dirichlet(np.ones(NUM_CLASSES) * 0.8)
    base[rng.integers(0, NUM_CLASSES)] += 3.0
    probs = base / base.sum()
    pred_idx = int(probs.argmax())
    confidence = float(probs[pred_idx])

    individual = {
        "Swin-Tiny": {
            "probs": probs,
            "pred": pred_idx,
            "conf": min(0.99, confidence + 0.02),
        },
        "DenseNet-121": {
            "probs": probs * 0.95 + rng.dirichlet(np.ones(2)) * 0.05,
            "pred": pred_idx,
            "conf": max(0.70, confidence - 0.05),
        },
        "EfficientNet-B4": {
            "probs": probs * 0.92 + rng.dirichlet(np.ones(2)) * 0.08,
            "pred": pred_idx,
            "conf": max(0.65, confidence - 0.08),
        },
    }
    for k in individual:
        individual[k]["probs"] = individual[k]["probs"] / individual[k]["probs"].sum()

    return {
        "pred_idx": pred_idx,
        "pred_class": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "individual": individual,
        "ensemble_probs": probs,
        "is_referred": confidence < REFERRAL_THRESHOLD,
        "mode": "demo",
    }


def compute_gradcam(models, image: Image.Image, pred_idx: int):
    """
    Generate a simple Grad-CAM-style heatmap for DenseNet-121 if available.
    Returns a PIL Image (RGB overlay) or None.
    """
    if models is None or "dense" not in models:
        return _mock_cam(image)

    try:
        model = models["dense"]
        model.eval()

        # Hook the last dense block
        activations = []
        gradients = []

        def forward_hook(module, inp, out):
            activations.append(out)

        def backward_hook(module, grad_in, grad_out):
            gradients.append(grad_out[0])

        target_layer = model.backbone.features.denseblock4
        fh = target_layer.register_forward_hook(forward_hook)
        bh = target_layer.register_full_backward_hook(backward_hook)

        tensor = TRANSFORM_224(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        tensor.requires_grad = True

        logits = model(tensor)
        score = logits[0, pred_idx]
        model.zero_grad()
        score.backward()

        fh.remove()
        bh.remove()

        act = activations[0].detach()   # (1, C, H, W)
        grad = gradients[0].detach()

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return _overlay_cam(image, cam)
    except Exception as e:
        print(f"[Grad-CAM] failed: {e}")
        return _mock_cam(image)


def _overlay_cam(image: Image.Image, cam: np.ndarray):
    """Blend jet colormap CAM onto original image."""
    import matplotlib.cm as mplcm
    cam_img = Image.fromarray((mplcm.jet(cam)[:, :, :3] * 255).astype(np.uint8))
    cam_img = cam_img.resize(image.size, Image.BILINEAR)
    blended = Image.blend(image.convert("RGB"), cam_img, alpha=0.45)
    return blended


def _mock_cam(image: Image.Image):
    """Synthetic heatmap for demo mode."""
    import matplotlib.cm as mplcm
    rng = np.random.default_rng(42)
    h, w = 224, 224
    yy, xx = np.mgrid[0:h, 0:w]
    cam = rng.random((h, w)) * 0.3
    cx, cy = h // 2 + rng.integers(-30, 30), w // 2 + rng.integers(-30, 30)
    cam += np.exp(-((yy - cx) ** 2 + (xx - cy) ** 2) / (2 * 35 ** 2))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return _overlay_cam(image, cam)


def check_referral(confidence: float, threshold: float = REFERRAL_THRESHOLD):
    """Return (is_referred, label, color, message)."""
    if confidence < threshold:
        return (
            True,
            "Refer to Radiologist",
            "#DC2626",
            f"Model confidence ({confidence*100:.1f}%) is below the "
            f"{threshold*100:.0f}% safety threshold. This case should be "
            f"reviewed by a qualified radiologist before clinical use.",
        )
    return (
        False,
        "Auto-Classified",
        "#059669",
        f"Model confidence ({confidence*100:.1f}%) meets the "
        f"{threshold*100:.0f}% threshold for automatic classification. "
        f"Always correlate with clinical findings.",
    )
