# ExpiryGuard — Expiry Date Scanner & Shelf-Life Alert

**NDHU Advanced Computer Vision · Final Project**  
**Author:** Vo Cong Vinh (611421316) · **Repository:** https://github.com/611421316/Advance_CV_Final_project  
Three-stage computer vision pipeline: **Text Detection (Find) → Text Recognition (Read) → Date Validation & Shelf-Life Triage (Check)**.

## Problem
Small groceries, student convenience pantries, and community food banks receive hundreds of packaged items each week. Staff currently inspect expiry dates by eye—an error-prone task that leads to expired food remaining on shelves or wasted before donation.

## Prototype (Find → Read → Check)
- **v1 (Baseline)**: Raw phone photo → PaddleOCR (`rapidocr-onnxruntime`) → strict `YYYY-MM-DD` regex.
- **v2 (ExpiryGuard)**:
  1. EXIF/HEIC-safe loading (supports iPhone photos directly).
  2. Multi-pass image enhancement fallback (CLAHE local contrast + unsharp masking + morphological dot-joining grayscale pass for faint inkjet dates).
  3. Smart date parser: Gregorian (`YYYY-MM-DD`, `DD.MM.YYYY`, `YYYYMMDD`, `JUN 2027`), **Taiwan ROC years** (`115.12.31` → `2026-12-31`), OCR typo repair (`O→0`, `I/l→1`), and **MFG vs EXP disambiguation**.
  4. Actionable shelf-life triage (**EXPIRED** `<0d`, **URGENT** `0–7d`, **SOON** `8–30d`, **OK** `>30d`, **UNREADABLE**) + optional barcode reading (`zxing-cpp`).

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Launch the interactive web demo (for live testing & pitch video recording)
streamlit run app.py

# 3. Run quantitative v1 vs v2 evaluation on your own photos
python evaluate.py --data-dir data/my_photos --ref-date 2026-12-19
```

## Folder Structure
- `src/expiry_scanner.py` — Core v1/v2 OCR, preprocessing, date parsing, and annotation engine.
- `app.py` — Streamlit interactive demo UI (upload photos, compare v1 vs v2, export triage CSV).
- `evaluate.py` — Quantitative benchmark script + generates report-ready charts & side-by-side images in `results/`.
- `scripts/generate_samples.py` — Generates 6 synthetic test packages for quick smoke testing.
- `data/my_photos/` — Place your 20–30 phone photos and `labels.csv` here.

## SOTA Papers & Official Open-Source Code Used
Our prototype runs the official **PP-OCRv4** ONNX weights (`ch_PP-OCRv4_det_infer.onnx` 4.75 MB, `ch_PP-OCRv4_rec_infer.onnx` 10.86 MB, `ch_ppocr_mobile_v2.0_cls_infer.onnx` 0.59 MB — total **16.2 MB**), combining top-tier peer-reviewed SOTA methods:
1. **Text Detection (`Find`) — DBNet++**: Liao et al., *"Real-Time Scene Text Detection with Differentiable Binarization and Adaptive Scale Fusion"*, **IEEE TPAMI 2022** (`arXiv:2202.10304`, GitHub: `MhLiao/DB`, `PaddlePaddle/PaddleOCR`).
2. **Text Recognition (`Read`) — SVTR inside PP-OCRv3/v4**:
   - Du et al., *"SVTR: Scene Text Recognition with a Single Visual Model"*, **IJCAI 2022** (`arXiv:2205.00159`).
   - Li et al., *"PP-OCRv3: More Attempts for the Improvement of Ultra Lightweight OCR System"*, `arXiv:2206.03001`, and *PaddleOCR Technical Reports* (`PaddlePaddle/PaddleOCR`, Apache-2.0, executed via `rapidocr-onnxruntime`).
3. **Barcode Decoding**: `zxing-cpp` (Apache-2.0).
4. **Course**: Prof. Yueh-Cheng Huang, *Advanced Computer Vision and Practical Applications* (NDHU CSIE).
