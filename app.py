"""
ExpiryGuard — Interactive Demo App (Streamlit)
Designed for live demo & 5-8 minute sponsor pitch screen recording.

Run with:
    .venv/bin/streamlit run app.py
"""

from datetime import date
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from src.expiry_scanner import (
    draw_annotated_image,
    scan_image_v1,
    scan_image_v2,
)

st.set_page_config(
    page_title="ExpiryGuard — Food Expiry Scanner",
    page_icon="🥫",
    layout="wide",
)

st.title("🥫 ExpiryGuard — Expiry Date Scanner & Shelf-Life Alert")
st.caption(
    "Advanced Computer Vision Final Project · Find → Read → Check Pipeline "
    "with PP-OCRv4 (DBNet++ & SVTR ONNX) + CLAHE / Dot-Joining Preprocessing + Smart Date Parser"
)

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Prototype Version",
        options=["v2 (Improved — ExpiryGuard)", "v1 (Baseline)", "Compare v1 vs v2"],
        index=0,
    )
    ref_date = st.date_input("Reference Date (Today)", value=date(2026, 12, 20))
    show_all_boxes = st.checkbox("Show all OCR text boxes", value=True)
    decode_barcodes = st.checkbox("Also decode EAN/QR barcodes (zxing-cpp)", value=True)

    st.divider()
    st.markdown(
        """
        **Shelf-Life Triage Rules**
        - 🔴 **EXPIRED**: `< 0 days`
        - 🟠 **URGENT**: `0 – 7 days`
        - 🟡 **SOON**: `8 – 30 days`
        - 🟢 **OK**: `> 30 days`
        - ⚪ **UNREADABLE**: Manual check
        """
    )

# Input source: our own store photos or upload new photos
tab_mine, tab_upload = st.tabs(
    [
        "📱 My Phone Photos (統冠超市志學店)",
        "📸 Upload New Photos",
    ]
)

uploaded_items = []

with tab_mine:
    my_dir = Path("data/my_photos")
    my_imgs = sorted(
        [p for p in my_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".webp")]
    ) if my_dir.exists() else []
    if my_imgs:
        default_picks = [
            name for name in ["image_08.jpg", "image_12.jpg", "image_13.jpg", "image_17.jpg", "image_19.jpg"]
            if (my_dir / name).exists()
        ] or [p.name for p in my_imgs[:5]]
        picked_mine = st.multiselect(
            "Select your own phone photos from Tong Kuan Supermarket (統冠超市志學店) to scan",
            options=[p.name for p in my_imgs],
            default=default_picks,
        )
        if st.button("Scan Selected Phone Photos", type="primary"):
            st.session_state["use_mine"] = picked_mine
        if st.session_state.get("use_mine"):
            for name in st.session_state["use_mine"]:
                p = my_dir / name
                if p.exists():
                    uploaded_items.append((p.name, p))
    else:
        st.info("Place your phone photos in `data/my_photos/`.")

with tab_upload:
    files = st.file_uploader(
        "Upload one or more package photos (JPG, PNG, HEIC)",
        type=["jpg", "jpeg", "png", "heic", "webp"],
        accept_multiple_files=True,
    )
    if files:
        uploaded_items = [(f.name, Image.open(f)) for f in files]

if not uploaded_items:
    st.info("Upload phone photos above (or switch to the Sample Pack tab) to run the prototype.")
    st.stop()

# Run scanner
rows = []
visuals = []

with st.spinner(f"Scanning {len(uploaded_items)} package photo(s)..."):
    for fname, src in uploaded_items:
        if mode == "v1 (Baseline)":
            res, bgr = scan_image_v1(src, filename=fname, reference_date=ref_date)
            ann = draw_annotated_image(bgr, res, show_all_ocr=show_all_boxes)
            visuals.append((fname, res, ann, None, None))
        elif mode == "v2 (Improved — ExpiryGuard)":
            res, bgr = scan_image_v2(
                src, filename=fname, reference_date=ref_date, decode_barcodes=decode_barcodes
            )
            ann = draw_annotated_image(bgr, res, show_all_ocr=show_all_boxes)
            visuals.append((fname, res, ann, None, None))
        else:
            res_v1, bgr = scan_image_v1(src, filename=fname, reference_date=ref_date)
            res_v2, _ = scan_image_v2(
                src, filename=fname, reference_date=ref_date, decode_barcodes=decode_barcodes
            )
            ann_v1 = draw_annotated_image(bgr, res_v1, show_all_ocr=show_all_boxes)
            ann_v2 = draw_annotated_image(bgr, res_v2, show_all_ocr=show_all_boxes)
            res = res_v2
            visuals.append((fname, res_v2, ann_v2, res_v1, ann_v1))

        rows.append(
            {
                "Photo": fname,
                "Status": res.status,
                "Expiry Date": res.expiry_date.isoformat() if res.expiry_date else "—",
                "Days Left": res.days_left if res.days_left is not None else 999999,
                "Confidence": round(res.confidence, 2),
                "Format": res.format_kind,
                "Pass Used": res.preprocessing_used,
                "Raw OCR Line": res.matched_text,
                "Barcode": ", ".join(b.text for b in res.barcodes) if res.barcodes else "—",
                "Notes": res.notes,
            }
        )

# Summary KPIs
df = pd.DataFrame(rows).sort_values(by="Days Left", ascending=True)
n_total = len(df)
n_expired = int((df["Status"] == "EXPIRED").sum())
n_urgent = int((df["Status"] == "URGENT").sum())
n_soon = int((df["Status"] == "SOON").sum())
n_ok = int((df["Status"] == "OK").sum())
n_unread = int((df["Status"] == "UNREADABLE").sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Packages", n_total)
c2.metric("🔴 Expired", n_expired)
c3.metric("🟠 Urgent (≤7d)", n_urgent)
c4.metric("🟡 Soon (≤30d)", n_soon)
c5.metric("⚪ Unreadable", n_unread)

# Sorted Shelf-Life Table
st.subheader("📋 Shelf-Life Priority List (Sorted by Days Left)")
display_df = df.copy()
display_df["Days Left"] = display_df["Days Left"].apply(lambda x: "—" if x == 999999 else int(x))


def _style_status(val: str) -> str:
    colors = {
        "EXPIRED": "background-color: #ffcccc; color: #900; font-weight: bold;",
        "URGENT": "background-color: #ffe0b2; color: #b23c17; font-weight: bold;",
        "SOON": "background-color: #fff9c4; color: #8c6d1f; font-weight: bold;",
        "OK": "background-color: #dcedc8; color: #2e7d32; font-weight: bold;",
        "UNREADABLE": "background-color: #e0e0e0; color: #424242;",
    }
    return colors.get(val, "")


st.dataframe(
    display_df.style.map(_style_status, subset=["Status"]),
    use_container_width=True,
    hide_index=True,
)

csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
st.download_button("⬇️ Download Triage List (CSV)", data=csv_bytes, file_name="expiry_triage.csv", mime="text/csv")

# Visual inspection gallery
st.subheader("🔍 Annotated Photos")
for fname, res, ann_bgr, res_v1, ann_v1_bgr in visuals:
    with st.expander(
        f"{fname} — {res.status} | EXP: {res.expiry_date.isoformat() if res.expiry_date else 'UNREADABLE'}",
        expanded=True,
    ):
        if ann_v1_bgr is not None and res_v1 is not None:
            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown(f"**v1 Baseline**: `{res_v1.status}` · `{res_v1.expiry_date or '—'}`")
                st.image(cv2.cvtColor(ann_v1_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_r:
                st.markdown(
                    f"**v2 ExpiryGuard**: `{res.status}` · `{res.expiry_date or '—'}` "
                    f"(pass: `{res.preprocessing_used}`, format: `{res.format_kind}`)"
                )
                st.image(cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            col_img, col_info = st.columns([2, 1])
            with col_img:
                st.image(cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_info:
                st.markdown(f"**Status:** `{res.status}`")
                st.markdown(f"**Expiry Date:** `{res.expiry_date or 'UNREADABLE'}`")
                st.markdown(f"**Days Left:** `{res.days_left if res.days_left is not None else '—'}`")
                st.markdown(f"**Matched OCR:** `{res.matched_text or '—'}` (conf `{res.confidence:.2f}`)")
                st.markdown(f"**Format:** `{res.format_kind}` · **Pass:** `{res.preprocessing_used}`")
                if res.notes:
                    st.info(res.notes)
                with st.expander("All OCR lines detected"):
                    for i, ob in enumerate(res.all_ocr_boxes):
                        st.text(f"{i:02d} ({ob.confidence:.2f}): {ob.text}")
