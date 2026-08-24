# Bone Fracture Type Classifier — Streamlit App

Professional web application for **binary bone fracture type classification**
(Comminuted vs Simple) developed as part of a BSc thesis.

## Features

- **Swin-Tiny** (primary) + DenseNet-121 + EfficientNet-B4 ensemble
- Temperature-scaled calibrated probabilities
- Confidence-based radiologist referral flag
- Grad-CAM explainability
- One-click PDF report
- Clean professional white clinical UI

## Quick start (local)

```bash
cd bone_fracture_app
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Hugging Face Spaces

1. Create a new **Space** → SDK = **Streamlit**
2. Upload all files in this folder
3. Edit `utils/model_inference.py`:

```python
HF_REPO_ID = "your-username/your-model-repo"

CKPT_FILENAMES = {
    "swin":  "best_swin_tiny.pth",
    "dense": "best_densenet121.pth",
    "eff":   "best_efficientnet_b4.pth",
}
```

4. Upload your three `.pth` checkpoints to a Hugging Face **Model** repo
5. The Space will download them automatically at runtime

## Demo mode

If `HF_REPO_ID` is still the placeholder (`YOUR_USERNAME/...`), the app
runs in **demo mode** with synthetic predictions so you can test the UI
immediately.

## Project structure

```
bone_fracture_app/
├── app.py                  # Main Streamlit UI
├── requirements.txt
├── README.md
├── Procfile
├── setup.sh
├── .streamlit/config.toml
├── static/css/style.css
└── utils/
    ├── model_inference.py  # Model loading + inference + Grad-CAM
    └── pdf_report.py       # PDF report generator
```

## Thesis context

This app is the deployment front-end for a full experimental pipeline that includes:

- Multiple CNN / Transformer baselines
- Temperature Scaling calibration
- Selective classification
- Cost-sensitive thresholds
- Test-Time Augmentation
- Structured error analysis
- Monte-Carlo Dropout uncertainty

**Disclaimer:** Research prototype only. Not a certified medical device.
"""

git init
git add .
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/akashalamin10/bone-2-app.git
git push -u origin main