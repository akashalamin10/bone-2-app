"""
PDF Report Generator for Bone Fracture Type Classification
"""

import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor, white, black
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT


def build_pdf(image, pred_class, confidence, ensemble_probs,
              individual, is_referred, class_names, class_info):
    """
    Build a professional single-page clinical-style PDF report.
    Returns bytes of the PDF.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="TitleMain",
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=HexColor("#1E1B4B"),
        alignment=TA_CENTER,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="SubHead",
        fontName="Helvetica",
        fontSize=9,
        textColor=HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SectionHead",
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=HexColor("#4F46E5"),
        spaceBefore=10,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        fontName="Helvetica",
        fontSize=9.5,
        textColor=HexColor("#0F172A"),
        leading=13,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="DiagName",
        fontName="Helvetica-Bold",
        fontSize=14,
        textColor=HexColor(class_info.get("color", "#0F172A")),
        alignment=TA_CENTER,
        spaceBefore=6,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="SmallNote",
        fontName="Helvetica-Oblique",
        fontSize=8,
        textColor=HexColor("#64748B"),
        alignment=TA_CENTER,
        spaceBefore=8,
    ))
    styles.add(ParagraphStyle(
        name="Footer",
        fontName="Helvetica",
        fontSize=7.5,
        textColor=HexColor("#94A3B8"),
        alignment=TA_CENTER,
    ))

    story = []

    # Header
    story.append(Paragraph("BONE FRACTURE TYPE CLASSIFIER", styles["TitleMain"]))
    story.append(Paragraph(
        "AI-Assisted Radiograph Analysis  ·  BSc Thesis System",
        styles["SubHead"]
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=HexColor("#4F46E5"), spaceAfter=8))

    # Meta
    now = datetime.now().strftime("%Y-%m-%d  %H:%M")
    meta_data = [
        ["Report Date:", now, "System:", "Swin-Tiny + Ensemble"],
        ["Classes:", "Comminuted  |  Simple", "Mode:", "Calibrated Inference"],
    ]
    meta_table = Table(meta_data, colWidths=[28*mm, 55*mm, 25*mm, 55*mm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), HexColor("#334155")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # Image
    img_buf = io.BytesIO()
    img_rgb = image.convert("RGB")
    img_rgb.thumbnail((320, 320))
    img_rgb.save(img_buf, format="PNG")
    img_buf.seek(0)
    rl_img = RLImage(img_buf, width=70*mm, height=70*mm)
    img_table = Table([[rl_img]], colWidths=[70*mm])
    img_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 6))

    # Diagnosis
    story.append(Paragraph("PREDICTED CLASSIFICATION", styles["SectionHead"]))
    story.append(Paragraph(pred_class, styles["DiagName"]))
    story.append(Paragraph(
        f"Confidence: <b>{confidence*100:.1f}%</b>",
        styles["BodyText2"]
    ))
    story.append(Paragraph(class_info.get("description", ""), styles["BodyText2"]))
    story.append(Spacer(1, 4))

    # Probability table
    story.append(Paragraph("CLASS PROBABILITIES", styles["SectionHead"]))
    prob_rows = [["Class", "Probability"]]
    for i, name in enumerate(class_names):
        p = ensemble_probs[i] if ensemble_probs is not None else 0
        prob_rows.append([name, f"{p*100:.1f}%"])
    prob_table = Table(prob_rows, colWidths=[90*mm, 40*mm])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4F46E5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
        ("BACKGROUND", (0, 1), (-1, -1), HexColor("#F8FAFC")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 6))

    # Individual models
    if individual:
        story.append(Paragraph("INDIVIDUAL MODEL OUTPUTS", styles["SectionHead"]))
        model_rows = [["Model", "Prediction", "Confidence"]]
        for mname, minfo in individual.items():
            pidx = minfo["pred"]
            model_rows.append([
                mname,
                class_names[pidx],
                f"{minfo['conf']*100:.1f}%",
            ])
        model_table = Table(model_rows, colWidths=[45*mm, 60*mm, 30*mm])
        model_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#0D9488")),
            ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ALIGN", (2, 0), (2, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(model_table)
        story.append(Spacer(1, 6))

    # Referral
    story.append(Paragraph("REFERRAL DECISION", styles["SectionHead"]))
    if is_referred:
        msg = (
            f"<b>Refer to Radiologist</b> — Confidence ({confidence*100:.1f}%) "
            f"is below the safety threshold. Human review is recommended."
        )
    else:
        msg = (
            f"<b>Auto-Classified</b> — Confidence ({confidence*100:.1f}%) meets "
            f"the safety threshold. Correlate with clinical findings."
        )
    story.append(Paragraph(msg, styles["BodyText2"]))

    # Clinical note
    story.append(Paragraph("CLINICAL NOTE", styles["SectionHead"]))
    story.append(Paragraph(class_info.get("note", ""), styles["BodyText2"]))

    # Disclaimer
    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.6, color=HexColor("#CBD5E1"), spaceAfter=6))
    story.append(Paragraph(
        "DISCLAIMER: This report is generated by an AI research system developed for a "
        "BSc thesis. It is intended for research and educational purposes only and must "
        "not be used as the sole basis for clinical diagnosis or treatment decisions. "
        "Always consult a qualified radiologist.",
        styles["SmallNote"]
    ))
    story.append(Paragraph(
        "Bone Fracture Type Classification  ·  BSc Thesis Project",
        styles["Footer"]
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
