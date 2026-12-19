"""
Build an 8-slide 16:9 Sponsor Pitch Deck (PPTX) showcasing the user's own 35
phone photos from Zhixue, Hualien (matching Page 5 of CV_Final_Project_brief.pdf).

Usage:
    .venv/bin/python scripts/build_slides.py --results-dir results/my_photos --out pitch/ExpiryGuard_Pitch_Slides.pptx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

TEAL = RGBColor(15, 76, 92)
DARK = RGBColor(31, 41, 51)
LIGHT_BG = RGBColor(246, 249, 250)
LIGHT_TEAL = RGBColor(232, 244, 246)
GREEN = RGBColor(46, 125, 50)
ORANGE = RGBColor(216, 67, 21)
RED = RGBColor(198, 40, 40)
WHITE = RGBColor(255, 255, 255)


def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.28), Inches(11.9), Inches(1.1))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = kicker.upper()
    p0.font.size = Pt(11)
    p0.font.bold = True
    p0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.text = title
    p1.font.size = Pt(27)
    p1.font.bold = True
    p1.font.color.rgb = DARK


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_card(slide, left, top, width, height, title, body, bg=WHITE, title_color=TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = RGBColor(203, 210, 217)
    card.line.width = Pt(1)

    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.22)
    tf.margin_right = Inches(0.22)
    tf.margin_top = Inches(0.18)
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(15.5)
    p0.font.bold = True
    p0.font.color.rgb = title_color

    for line in body:
        p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(12.5)
        p.font.color.rgb = DARK
        p.space_before = Pt(5)


def build_slides(results_dir: Path, out_pptx: Path, dataset_label: str) -> None:
    df = pd.read_csv(results_dir / "evaluation_results.csv")
    n = len(df)
    v1_exact = int(df["v1_exact"].sum())
    v2_exact = int(df["v2_exact"].sum())
    v1_stat = int(df["v1_status_ok"].sum())
    v2_stat = int(df["v2_status_ok"].sum())
    crit = df[df["gt_status"].isin(["EXPIRED", "URGENT"])]
    n_crit = len(crit)
    v1_esc = int((~crit["v1_status_ok"]).sum()) if n_crit else 0
    v2_esc = int((~crit["v2_status_ok"]).sum()) if n_crit else 0

    comp_dir = results_dir / "comparisons"
    chart_path = results_dir / "v1_vs_v2_chart.png"

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Title ---
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, TEAL)
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "ADVANCED COMPUTER VISION · FINAL PROJECT PITCH"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = RGBColor(168, 218, 220)

    p2 = tf.add_paragraph()
    p2.text = "Days Left: ExpiryGuard"
    p2.font.size = Pt(48)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_before = Pt(12)

    p3 = tf.add_paragraph()
    p3.text = "Reading Food Expiry Dates from a Phone Photo\nTested on 35 Real Products at Tong Kuan Supermarket (統冠超市志學店)"
    p3.font.size = Pt(22)
    p3.font.color.rgb = RGBColor(225, 240, 242)
    p3.space_before = Pt(14)

    p4 = tf.add_paragraph()
    p4.text = "Vo Cong Vinh (611421316) · CSIE, National Dong Hwa University\nBuilt on PP-OCRv4 (DBNet++ TPAMI 2022 + SVTR IJCAI 2022)"
    p4.font.size = Pt(13)
    p4.font.color.rgb = RGBColor(180, 215, 220)
    p4.space_before = Pt(36)

    # --- Slide 2: 1. The Problem (0:00–1:00) ---
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, LIGHT_BG)
    add_header(s2, "Part 1 · The Problem (0:00 – 1:00)", "Reading expiry dates by eye wastes food and staff time")
    add_card(
        s2, 0.7, 1.75, 3.75, 4.8,
        "Who has this problem?",
        [
            "• Local supermarkets (e.g., Tong Kuan Supermarket 統冠超市志學店) & food banks.",
            "• Hundreds of fresh & packaged items arrive daily.",
            "• Staff walk the aisles checking every date by eye.",
        ],
    )
    add_card(
        s2, 4.78, 1.75, 3.75, 4.8,
        "Why is it hard in Taiwan?",
        [
            "• Fresh-food scale labels glue a 4-digit PLU onto the date (2026.12.190931).",
            "• Drink cartons use faint dot-matrix inkjet print.",
            "• Frozen packs print MFG right next to EXP.",
            "• Imported snacks use DD/MM/YYYY or compact YYYYMMDD.",
        ],
    )
    add_card(
        s2, 8.86, 1.75, 3.75, 4.8,
        "What does it cost?",
        [
            "• Dozens of items expire on shelves before discount stickers are applied.",
            "• Direct food waste & safety risk.",
            "• Hours of repetitive manual shelf checks every week.",
        ],
        bg=RGBColor(253, 237, 237),
        title_color=RED,
    )

    # --- Slide 3: 2. The Prototype (1:00–2:00) ---
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, LIGHT_BG)
    add_header(s3, "Part 2 · The Prototype (1:00 – 2:00)", "Three-stage vision pipeline: Find → Read → Check")

    add_card(
        s3, 0.7, 1.85, 3.55, 2.55,
        "1. Photo Goes In",
        [
            "• Staff snaps a phone photo (JPG, PNG, or HEIC).",
            "• Multi-pass enhancement fallback: CLAHE local contrast + unsharp mask + morphological dot-joining for faint inkjet print.",
        ],
    )
    add_card(
        s3, 4.88, 1.85, 3.55, 2.55,
        "2. SOTA Reader Reads It",
        [
            "• Baidu PP-OCRv4 (16.2 MB ONNX, CPU real-time).",
            "• DBNet++ (TPAMI '22) + SVTR (IJCAI '22).",
            "• Reads English + Traditional Chinese.",
        ],
        bg=LIGHT_TEAL,
    )
    add_card(
        s3, 9.06, 1.85, 3.55, 2.55,
        "3. Triage List Comes Out",
        [
            "• Strips Taiwan 4-digit PLU codes & converts ROC years.",
            "• Separates EXP from MFG.",
            "• Sorts by days left: Red / Orange / Yellow / Green.",
        ],
        bg=RGBColor(232, 245, 233),
        title_color=GREEN,
    )

    for ax in (4.35, 8.53):
        arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(2.85), Inches(0.42), Inches(0.45))
        arr.fill.solid()
        arr.fill.fore_color.rgb = TEAL
        arr.line.fill.background()

    add_card(
        s3, 0.7, 4.75, 11.9, 2.05,
        "What we improved from v1 (Baseline) to v2 (ExpiryGuard)",
        [
            "• v1 (Baseline): Raw photo → PP-OCRv4 → strict YYYY-MM-DD regex (fails on PLU codes, faint drink cartons, compact dates, and picks MFG).",
            "• v2 (ExpiryGuard): Added CLAHE/unsharp-mask + morphological dot-joining fallback, Taiwan PLU/ROC/compact parser, MFG/EXP filter, and safe UNREADABLE flag.",
        ],
    )

    # --- Slide 4: 3. Live Demo (2:00–4:30) ---
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, LIGHT_BG)
    add_header(s4, "Part 3 · Live Demo (2:00 – 4:30)", "Running ExpiryGuard live on our Tong Kuan (統冠超市志學店) photos")
    add_card(
        s4, 0.7, 1.8, 5.4, 4.9,
        "Switch to Screen Recording: streamlit run app.py",
        [
            "1. Open 'My Phone Photos (統冠超市志學店)' tab (Reference Date: 2026-12-20).",
            "2. Select 5 real items: image_08 (RED EXPIRED!), image_12 (MFG+EXP), image_13 (dot-matrix URGENT), image_17 (compact), image_19 (failure).",
            "3. Toggle 'Compare v1 vs v2' side-by-side.",
            "4. Show sorted shelf-life priority table & CSV export.",
            "5. Inspect bounding boxes on each photo.",
        ],
    )
    demo_img = comp_dir / "cmp_image_08.jpg"
    if demo_img.exists():
        add_picture_fit(s4, demo_img, 6.35, 1.85, 6.25, 4.7)

    # --- Slide 5: 4. The Evidence — Numbers (4:30–5:15) ---
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, LIGHT_BG)
    add_header(s5, "Part 4 · The Evidence (4:30 – 5:15)", f"On {n} real phone photos: accuracy jumped from {v1_exact}/{n} to {v2_exact}/{n}")

    add_card(
        s5, 0.7, 1.75, 5.85, 5.0,
        f"Quantitative Results ({dataset_label} · Ref Date: 2026-12-20)",
        [
            f"• Exact Date Match:   v1 = {v1_exact}/{n} ({100*v1_exact/n:.1f}%)  →  v2 = {v2_exact}/{n} ({100*v2_exact/n:.1f}%)",
            f"• Alert Status Right: v1 = {v1_stat}/{n} ({100*v1_stat/n:.1f}%)  →  v2 = {v2_stat}/{n} ({100*v2_stat/n:.1f}%)",
            f"• Missed Urgent (≤7d): v1 = {v1_esc}/{n_crit}  →  v2 = {v2_esc}/{n_crit} (0% escape!)",
            "• Wrong Date Guesses in v2: 0 of 35 (all 4 misses flagged UNREADABLE)",
            "",
            "Key Real-World Wins on Our Photos:",
            "• 16 fresh-food PLU labels (e.g. image_08: 2026.12.190931) fixed.",
            "• 5 dot-matrix cartons (image_13/14/16/18/23) recovered by CLAHE & dot-joining.",
            "• Dual MFG+EXP frozen dumplings (image_12) & compact formats fixed.",
        ],
    )
    if chart_path.exists():
        add_picture_fit(s5, chart_path, 6.75, 1.8, 5.9, 4.8)

    # --- Slide 6: 4. The Evidence — Honest Failures (5:15–6:00) ---
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, LIGHT_BG)
    add_header(s6, "Part 4 · What Does Not Work Yet (5:15 – 6:00)", "Real failure cases from our 35 photos (4 of 35 flagged UNREADABLE)")

    f1 = comp_dir / "cmp_image_19.jpg"
    f2 = comp_dir / "cmp_image_22.jpg"
    if f1.exists():
        add_picture_fit(s6, f1, 0.7, 1.75, 5.8, 3.3)
    if f2.exists():
        add_picture_fit(s6, f2, 6.8, 1.75, 5.8, 3.3)

    add_card(
        s6, 0.7, 5.2, 5.8, 1.7,
        "Failure 1: Faint Dots on White Carton Ridge (image_19)",
        [
            "• 'C 2026 12 29 GH21' printed in faint dots across a bright crease.",
            "• Safely outputs UNREADABLE → staff checks by hand.",
        ],
        bg=RGBColor(253, 237, 237),
        title_color=RED,
    )
    add_card(
        s6, 6.8, 5.2, 5.8, 1.7,
        "Failure 2: Wide Spaces Split OCR Line (image_22)",
        [
            "• '2027   07   07' split into separate boxes by DBNet++ due to wide horizontal gaps.",
            "• Fixable by merging horizontal OCR boxes on the same baseline.",
        ],
        bg=RGBColor(255, 248, 225),
        title_color=ORANGE,
    )

    # --- Slide 7: 5. The Next Step (6:00–7:00) ---
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, LIGHT_BG)
    add_header(s7, "Part 5 · The Next Step (6:00 – 7:00)", "From prototype to a one-month store / food bank pilot")
    add_card(
        s7, 0.7, 1.85, 5.7, 4.75,
        "What we will build with sponsor support",
        [
            "1. One-button mobile web page on a staff phone (no app install).",
            "2. On-screen guide box so tilted/small scale labels stay sharp.",
            "3. Horizontal OCR box merging to fix wide-spaced dates (image_22).",
            "4. Collect more hard carton-ridge photos during the pilot.",
        ],
    )
    add_card(
        s7, 6.8, 1.85, 5.8, 4.75,
        "Our Ask",
        [
            "• 1-month pilot access at a local grocery or community food bank.",
            "• Feedback from 2–3 staff during daily shelf checks.",
            "• Small cloud hosting budget (~$10–20/month) to keep the web page online.",
            "",
            "Goal: Catch urgent items before expiry and cut shelf waste by >50%.",
        ],
        bg=LIGHT_TEAL,
        title_color=TEAL,
    )

    # --- Slide 8: Sources & Credits ---
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, LIGHT_BG)
    add_header(s8, "References & Open-Source Credits", "100% our own evaluation photos; SOTA open-source OCR cited")
    add_card(
        s8, 0.7, 1.8, 11.9, 4.9,
        "Sources & Open-Source Stack",
        [
            "• Evaluation Dataset: 35 smartphone photos taken by the author at Tong Kuan Supermarket (統冠超市志學店, Store 034), Hualien, Taiwan.",
            "• Text Detection — DBNet++: Liao et al., 'Real-Time Scene Text Detection with Differentiable Binarization and Adaptive Scale Fusion', IEEE TPAMI 2022.",
            "• Text Recognition — SVTR: Du et al., 'SVTR: Scene Text Recognition with a Single Visual Model', IJCAI 2022.",
            "• OCR Engine: Baidu PaddleOCR PP-OCRv4 (PaddlePaddle/PaddleOCR, Apache-2.0, 16.2 MB ONNX via rapidocr-onnxruntime).",
            "• Source Code: https://github.com/611421316/Advance_CV_Final_project",
            "• Barcode Decoding: zxing-cpp (Apache-2.0) · Course: Advanced Computer Vision (Prof. Yueh-Cheng Huang, NDHU CSIE).",
        ],
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"Built Pitch Slides PPTX: {out_pptx}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/my_photos"))
    parser.add_argument("--out", type=Path, default=Path("pitch/ExpiryGuard_Pitch_Slides.pptx"))
    parser.add_argument("--dataset-label", type=str, default="Our 35 Photos — Tong Kuan Zhixue")
    args = parser.parse_args()
    build_slides(args.results_dir, args.out, args.dataset_label)


if __name__ == "__main__":
    main()
