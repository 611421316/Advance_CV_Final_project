#!/usr/bin/env bash
# One-command pipeline to re-run evaluation + rebuild Report PDF + rebuild Pitch Slides
# Usage (once your own phone photos & labels.csv are in data/my_photos/):
#   bash scripts/rebuild_all.sh data/my_photos 2026-12-19 "My Own Taiwan Phone Photos"
set -euo pipefail

DATA_DIR="${1:-data/expdate_real}"
REF_DATE="${2:-2021-06-01}"
LABEL="${3:-ExpDate Real Benchmark, Seker & Ahn 2022}"
RUN_NAME="$(basename "$DATA_DIR")"
RES_DIR="results/${RUN_NAME}"

.venv/bin/python evaluate.py --data-dir "$DATA_DIR" --ref-date "$REF_DATE" --out-dir "$RES_DIR"
.venv/bin/python scripts/build_report_pdf.py --results-dir "$RES_DIR" --out report/ExpiryGuard_Final_Report.pdf --dataset-label "$LABEL"
.venv/bin/python scripts/build_slides.py --results-dir "$RES_DIR" --out pitch/ExpiryGuard_Pitch_Slides.pptx --dataset-label "$LABEL"

echo "Done! Updated:"
echo "  - $RES_DIR/evaluation_results.csv"
echo "  - $RES_DIR/v1_vs_v2_chart.png"
echo "  - report/ExpiryGuard_Final_Report.pdf"
echo "  - pitch/ExpiryGuard_Pitch_Slides.pptx"
