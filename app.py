"""
=============================================================
Bone Fracture Type Classifier — Streamlit Web Application
BSc Thesis · Professional Clinical UI
=============================================================
Binary classification: Comminuted vs Simple Bone Fracture
Primary model: Swin-Tiny (calibrated) + optional ensemble
"""

import streamlit as st
import numpy as np
from PIL import Image
import io
import base64
import textwrap

from utils.model_inference import (
    load_all_models,
    run_inference,
    compute_gradcam,
    check_referral,
    CLASS_NAMES,
    REFERRAL_THRESHOLD,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bone Fracture AI | Type Classifier",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Helpers ──────────────────────────────────────────────────────────────────
def md(html: str):
    st.markdown(textwrap.dedent(html), unsafe_allow_html=True)


def load_css():
    try:
        with open("static/css/style.css", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass


load_css()

# ── Class metadata ───────────────────────────────────────────────────────────
CLASS_INFO = {
    "Comminuted Bone Fracture": {
        "display": "Comminuted Bone Fracture",
        "severity": "Complex",
        "color": "#DC2626",
        "description": (
            "The bone is broken into three or more fragments. Comminuted fractures "
            "are typically caused by high-energy trauma and often require surgical "
            "fixation (ORIF) for proper healing."
        ),
        "note": (
            "Urgent orthopaedic review is recommended. Assess for associated soft-tissue "
            "injury, neurovascular status, and consider CT if fragment displacement is unclear."
        ),
    },
    "Simple Bone Fracture": {
        "display": "Simple Bone Fracture",
        "severity": "Simple",
        "color": "#059669",
        "description": (
            "A clean break with two main fragments and minimal comminution. "
            "Simple fractures generally have a more favourable prognosis and may be "
            "managed conservatively or with standard fixation depending on location and displacement."
        ),
        "note": (
            "Correlate with clinical examination. Immobilisation and orthopaedic follow-up "
            "as per local protocol. Re-image if pain persists or displacement is suspected."
        ),
    },
}

MODEL_DISPLAY = {
    "Swin-Tiny": "#4F46E5",
    "DenseNet-121": "#0D9488",
    "EfficientNet-B4": "#7C3AED",
}


# ── Load models (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading bone fracture models…")
def get_models():
    return load_all_models()


models = get_models()

# ── Status banner ────────────────────────────────────────────────────────────
if models:
    md("""
    <div class="status-banner status-live">
        <strong>Live inference active</strong> — Swin-Tiny + DenseNet-121 + EfficientNet-B4
        loaded with temperature scaling and confidence-based referral.
    </div>
    """)
else:
    md("""
    <div class="status-banner status-demo">
        <strong>Demo mode</strong> — model checkpoints not found.
        Edit <code>HF_REPO_ID</code> and checkpoint filenames in
        <code>utils/model_inference.py</code> after uploading your
        <code>.pth</code> files to Hugging Face Hub.
    </div>
    """)

# ── Header ───────────────────────────────────────────────────────────────────
md("""
<div class="app-header">
  <div class="header-left">
    <div class="logo-wordmark">
      <span class="logo-main">BONE</span><span class="logo-accent">-FRACTURE AI</span>
    </div>
    <p class="app-subtitle">
      Calibrated deep-learning system for binary fracture-type classification
      on plain radiographs — Comminuted vs Simple
    </p>
  </div>
  <div class="header-stats">
    <div class="stat-chip">
      <span class="stat-val">99.4%</span>
      <span class="stat-lbl">Best Acc (TTA)</span>
    </div>
    <div class="stat-chip">
      <span class="stat-val">2</span>
      <span class="stat-lbl">Classes</span>
    </div>
    <div class="stat-chip">
      <span class="stat-val">3</span>
      <span class="stat-lbl">Models</span>
    </div>
  </div>
</div>
""")

# ── Pipeline bar ─────────────────────────────────────────────────────────────
md("""
<div class="pipeline-bar">
  <span class="pipe-model" style="color:#4F46E5;">Swin-Tiny</span>
  <span class="pipe-sep">+</span>
  <span class="pipe-model" style="color:#0D9488;">DenseNet-121</span>
  <span class="pipe-sep">+</span>
  <span class="pipe-model" style="color:#7C3AED;">EfficientNet-B4</span>
  <span class="pipe-sep pipe-arrow">→</span>
  <span class="pipe-model pipe-gate">Calibrated Ensemble</span>
</div>
""")

# ── Upload section ───────────────────────────────────────────────────────────
md("""
<div class="section-card">
  <h3 class="section-title">Upload Radiograph</h3>
  <p class="section-desc">
    Upload a plain X-ray image (JPG / PNG). The system will classify the fracture
    type and provide calibrated confidence with an optional radiologist referral flag.
  </p>
</div>
""")

md("""
<div class="upload-hint">
  <strong>Supported:</strong> JPG, JPEG, PNG &nbsp;·&nbsp;
  <strong>Tip:</strong> Use a clear frontal or lateral view centred on the fracture site.
  Avoid heavily annotated or multi-panel images for best results.
</div>
""")

uploaded = st.file_uploader(
    "Choose an X-ray image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

# ── Main inference ───────────────────────────────────────────────────────────
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")

    col_img, col_spacer = st.columns([1, 1.2])
    with col_img:
        st.image(image, caption="Uploaded radiograph", use_container_width=True)

    with st.spinner("Running calibrated inference…"):
        result = run_inference(models, image)

    pred_class = result["pred_class"]
    confidence = result["confidence"]
    ensemble_probs = result["ensemble_probs"]
    individual = result["individual"]
    is_referred = result["is_referred"]
    mode = result["mode"]
    info = CLASS_INFO[pred_class]

    is_ref, ref_label, ref_color, ref_msg = check_referral(confidence)

    # ── Diagnosis hero ───────────────────────────────────────────────────────
    md(f"""
    <div class="section-card result-hero">
      <div class="diagnosis-row">
        <div class="diagnosis-body">
          <div class="diagnosis-meta-row">
            <span class="diagnosis-mode-tag">{'Live' if mode == 'live' else 'Demo'} mode</span>
            <span class="severity-badge"
                  style="background:{info['color']}18;color:{info['color']};border:1px solid {info['color']}55;">
              {info['severity']}
            </span>
          </div>
          <h2 class="diagnosis-name" style="color:{info['color']};">{info['display']}</h2>
          <p class="disease-description">{info['description']}</p>
          <div class="confidence-inline">
            <span class="ci-label">Confidence</span>
            <div class="ci-track">
              <div class="ci-fill"
                   style="width:{confidence*100:.1f}%; background:{info['color']};"></div>
            </div>
            <span class="ci-val" style="color:{info['color']};">{confidence*100:.1f}%</span>
          </div>
        </div>
        <div class="confidence-ring-wrapper">
          <svg class="conf-svg" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
            <circle cx="60" cy="60" r="52" fill="none"
                    stroke="#E2E8F0" stroke-width="10"/>
            <circle cx="60" cy="60" r="52" fill="none"
                    stroke="{info['color']}" stroke-width="10"
                    stroke-dasharray="{confidence * 326.7:.1f} 326.7"
                    stroke-dashoffset="81.7"
                    stroke-linecap="round"/>
            <text x="60" y="56" text-anchor="middle" font-size="22"
                  font-weight="700" fill="{info['color']}"
                  font-family="JetBrains Mono,monospace">{confidence*100:.0f}%</text>
            <text x="60" y="74" text-anchor="middle" font-size="10"
                  fill="#64748B"
                  font-family="Inter,sans-serif">confidence</text>
          </svg>
        </div>
      </div>
    </div>
    """)

    # ── Clinical note ────────────────────────────────────────────────────────
    md(f"""
    <div class="section-card action-card">
      <div class="action-label">Clinical Note</div>
      <p class="action-text">{info['note']}</p>
    </div>
    """)

    # ── Referral decision ────────────────────────────────────────────────────
    ref_class = "referral-warn" if is_ref else "referral-ok"
    md(f"""
    <div class="section-card scs-card">
      <h3 class="section-title">Referral Decision</h3>
      <p class="section-desc">
        Confidence-based selective classification (threshold = {REFERRAL_THRESHOLD*100:.0f}%).
        Low-confidence cases are flagged for radiologist review.
      </p>
      <div class="{ref_class}">
        <strong>{ref_label}</strong><br/>
        {ref_msg}
      </div>
    </div>
    """)

    # ── Class probabilities ──────────────────────────────────────────────────
    md("""
    <div class="section-card">
      <h3 class="section-title">Class Probabilities</h3>
      <p class="section-desc">Calibrated ensemble probabilities for each fracture type.</p>
    </div>
    """)

    for i, name in enumerate(CLASS_NAMES):
        p = float(ensemble_probs[i])
        color = CLASS_INFO[name]["color"]
        md(f"""
        <div class="prob-row">
          <div class="prob-label">{name}</div>
          <div class="prob-track">
            <div class="prob-fill" style="width:{p*100:.1f}%; background:{color};"></div>
          </div>
          <div class="prob-val">{p*100:.1f}%</div>
        </div>
        """)

    # ── Individual models ────────────────────────────────────────────────────
    if individual:
        md("""
        <div class="section-card">
          <h3 class="section-title">Individual Model Predictions</h3>
          <p class="section-desc">
            Each backbone was trained independently with gradual unfreezing and
            temperature scaling. Soft-voting ensemble combines their outputs.
          </p>
          <div class="model-grid">
        """)
        for mname, minfo in individual.items():
            pidx = minfo["pred"]
            mcolor = MODEL_DISPLAY.get(mname, "#4F46E5")
            pred_name = CLASS_NAMES[pidx]
            pred_color = CLASS_INFO[pred_name]["color"]
            md(f"""
            <div class="model-card">
              <div class="model-card-name" style="color:{mcolor};">{mname}</div>
              <div class="model-card-pred" style="color:{pred_color};">{pred_name}</div>
              <div class="model-card-conf" style="color:{mcolor};">{minfo['conf']*100:.1f}%</div>
            </div>
            """)
        md("</div></div>")

    # ── Grad-CAM ─────────────────────────────────────────────────────────────
    md("""
    <div class="section-card">
      <h3 class="section-title">Explainability — Grad-CAM</h3>
      <p class="section-desc">
        Visual explanation of where the model focused (DenseNet-121 backbone).
        Warmer colours indicate higher importance for the predicted class.
      </p>
    </div>
    """)

    with st.spinner("Generating Grad-CAM…"):
        cam_img = compute_gradcam(models, image, result["pred_idx"])

    g1, g2, g3 = st.columns(3)
    with g1:
        st.image(image, caption="Original", use_container_width=True)
    with g2:
        if cam_img is not None:
            st.image(cam_img, caption="Grad-CAM Overlay", use_container_width=True)
        else:
            st.info("Grad-CAM unavailable")
    with g3:
        # Simple side-by-side comparison message
        st.markdown(
            f"""
            <div style="padding:16px;background:#F1F5F9;border-radius:12px;height:100%;">
              <p style="font-size:0.85rem;color:#475569;line-height:1.5;margin:0;">
                <strong>Interpretation</strong><br/><br/>
                The heatmap highlights regions the model considered most
                discriminative for <strong style="color:{info['color']};">{pred_class}</strong>.
                In correct predictions, attention typically concentrates on the
                fracture line and adjacent cortical bone.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Metrics pills ────────────────────────────────────────────────────────
    md(f"""
    <div class="section-card">
      <h3 class="section-title">Inference Summary</h3>
      <div class="metric-row">
        <div class="metric-pill">
          <div class="metric-pill-val">{confidence*100:.1f}%</div>
          <div class="metric-pill-lbl">Confidence</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-val">{'Yes' if is_ref else 'No'}</div>
          <div class="metric-pill-lbl">Referral Flag</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-val">{len(individual)}</div>
          <div class="metric-pill-lbl">Models Used</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-val">{mode.upper()}</div>
          <div class="metric-pill-lbl">Mode</div>
        </div>
      </div>
    </div>
    """)

    # ── PDF download ─────────────────────────────────────────────────────────
    md("""
    <div class="section-card">
      <h3 class="section-title">Download Report</h3>
      <p class="section-desc">
        Generate a single-page PDF summary suitable for research documentation.
      </p>
    </div>
    """)

    try:
        from utils.pdf_report import build_pdf
        pdf_bytes = build_pdf(
            image=image,
            pred_class=pred_class,
            confidence=confidence,
            ensemble_probs=ensemble_probs,
            individual=individual,
            is_referred=is_ref,
            class_names=CLASS_NAMES,
            class_info=info,
        )
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"bone_fracture_report_{pred_class.replace(' ', '_')}.pdf",
            mime="application/pdf",
        )
    except Exception as e:
        st.warning(f"PDF generation unavailable: {e}")

else:
    # Empty state
    md("""
    <div class="section-card" style="text-align:center; padding:40px 26px;">
      <p style="font-size:2.5rem; margin:0 0 12px 0;">🦴</p>
      <h3 class="section-title" style="text-align:center;">No image uploaded yet</h3>
      <p class="section-desc" style="text-align:center; max-width:420px; margin:0 auto;">
        Upload a bone radiograph above to run fracture-type classification
        with calibrated confidence and explainability.
      </p>
    </div>
    """)

# ── About / Thesis info ──────────────────────────────────────────────────────
with st.expander("About this system (Thesis overview)"):
    st.markdown("""
**Bone Fracture Type Classification — BSc Thesis**

This application demonstrates a complete deep-learning pipeline for binary
classification of bone fracture type on plain radiographs:

| Component | Details |
|-----------|---------|
| **Classes** | Comminuted Bone Fracture · Simple Bone Fracture |
| **Best model** | Swin-Tiny (Test Acc ≈ 98.3%, TTA ≈ 99.4%) |
| **Supporting models** | DenseNet-121, EfficientNet-B4 |
| **Calibration** | Temperature Scaling |
| **Selective classification** | Confidence-based referral |
| **Explainability** | Grad-CAM (CNN backbones) |
| **Extra analysis** | Cost-sensitive thresholds, MC-Dropout uncertainty, TTA |

**Important:** This is a research prototype developed for a BSc thesis.
It is **not** a certified medical device and must not be used as the sole
basis for clinical decisions. Always involve a qualified radiologist.
    """)

# ── Footer ───────────────────────────────────────────────────────────────────
md("""
<div class="app-footer">
  <strong>Bone Fracture Type Classifier</strong> · BSc Thesis Project<br/>
  Research use only · Not for clinical diagnosis
</div>
""")
