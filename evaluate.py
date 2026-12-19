"""
Automated Evaluation Script: Compare v1 (Baseline) vs v2 (ExpiryGuard)
Reads a folder of images + labels.csv, computes exact date accuracy, status accuracy,
missed urgent/expired rate (escape), and exports report-ready figures to results/.

Usage:
    .venv/bin/python evaluate.py --data-dir data/sample_synthetic --ref-date 2026-12-19
    .venv/bin/python evaluate.py --data-dir data/my_photos --ref-date 2026-12-19
"""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.expiry_scanner import (
    classify_shelf_life,
    draw_annotated_image,
    scan_image_v1,
    scan_image_v2,
)


def parse_gt_date(val: str) -> date | None:
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "unreadable"):
        return None
    return datetime.strptime(s, "%Y-%m-%d").date()


def evaluate_dataset(data_dir: Path, ref_date: date, out_dir: Path) -> None:
    labels_path = data_dir / "labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing {labels_path}. Copy labels_template.csv and fill your ground truth dates.")

    df_gt = pd.read_csv(labels_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = out_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for _, row in df_gt.iterrows():
        fname = str(row["filename"]).strip()
        img_path = data_dir / fname
        if not img_path.exists():
            print(f"[WARN] Missing image: {img_path}")
            continue

        gt_date = parse_gt_date(row["true_expiry_date"])
        _, gt_status = classify_shelf_life(gt_date, ref_date)
        category = str(row.get("category", "general"))

        res_v1, bgr = scan_image_v1(img_path, filename=fname, reference_date=ref_date)
        res_v2, _ = scan_image_v2(img_path, filename=fname, reference_date=ref_date)

        v1_exact = res_v1.expiry_date == gt_date
        v2_exact = res_v2.expiry_date == gt_date
        v1_status_ok = res_v1.status == gt_status
        v2_status_ok = res_v2.status == gt_status

        # Save side-by-side comparison image for Report / Slides
        ann_v1 = draw_annotated_image(bgr, res_v1, show_all_ocr=False)
        ann_v2 = draw_annotated_image(bgr, res_v2, show_all_ocr=False)
        side_by_side = np.hstack([ann_v1, ann_v2])
        cv2.imwrite(str(comp_dir / f"cmp_{Path(fname).stem}.jpg"), side_by_side)

        records.append(
            {
                "filename": fname,
                "category": category,
                "gt_date": gt_date.isoformat() if gt_date else "NONE",
                "gt_status": gt_status,
                "v1_date": res_v1.expiry_date.isoformat() if res_v1.expiry_date else "UNREADABLE",
                "v1_exact": v1_exact,
                "v1_status_ok": v1_status_ok,
                "v2_date": res_v2.expiry_date.isoformat() if res_v2.expiry_date else "UNREADABLE",
                "v2_exact": v2_exact,
                "v2_status_ok": v2_status_ok,
                "v2_format": res_v2.format_kind,
                "v2_pass": res_v2.preprocessing_used,
                "v2_conf": round(res_v2.confidence, 3),
                "v2_raw": res_v2.matched_text,
            }
        )

    res_df = pd.DataFrame(records)
    if res_df.empty:
        print("No images evaluated.")
        return

    n = len(res_df)
    v1_exact_n = int(res_df["v1_exact"].sum())
    v2_exact_n = int(res_df["v2_exact"].sum())
    v1_stat_n = int(res_df["v1_status_ok"].sum())
    v2_stat_n = int(res_df["v2_status_ok"].sum())

    # Escape check: among truly EXPIRED/URGENT items, how many were wrongly marked OK?
    critical = res_df[res_df["gt_status"].isin(["EXPIRED", "URGENT"])]
    v1_escape = int((~critical["v1_status_ok"]).sum()) if len(critical) else 0
    v2_escape = int((~critical["v2_status_ok"]).sum()) if len(critical) else 0

    print("\n" + "=" * 72)
    print(f"EVALUATION SUMMARY ({n} packages | Reference date: {ref_date.isoformat()})")
    print("=" * 72)
    print(f"  v1 (Baseline)   : Exact Date = {v1_exact_n}/{n} ({100*v1_exact_n/n:.1f}%) | Alert Status = {v1_stat_n}/{n}")
    print(f"  v2 (ExpiryGuard): Exact Date = {v2_exact_n}/{n} ({100*v2_exact_n/n:.1f}%) | Alert Status = {v2_stat_n}/{n}")
    if len(critical):
        print(f"  Critical (Expired/Urgent) missed: v1 = {v1_escape}/{len(critical)} | v2 = {v2_escape}/{len(critical)}")
    print("-" * 72)
    print(res_df[["filename", "category", "gt_date", "v1_date", "v2_date", "v2_exact", "v2_pass"]].to_string(index=False))

    # Save CSV
    res_df.to_csv(out_dir / "evaluation_results.csv", index=False, encoding="utf-8-sig")

    # Generate clean bar chart for Report / Slides
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=180)
    metrics = ["Exact Date Match", "Alert Status Match"]
    v1_vals = [v1_exact_n, v1_stat_n]
    v2_vals = [v2_exact_n, v2_stat_n]
    x = np.arange(len(metrics))
    width = 0.34

    b1 = ax.bar(x - width / 2, v1_vals, width, label="v1 Baseline", color="#90a4ae")
    b2 = ax.bar(x + width / 2, v2_vals, width, label="v2 ExpiryGuard", color="#2e7d32")

    ax.set_ylabel(f"Packages Correct (out of {n})")
    ax.set_title(f"ExpiryGuard Evaluation: v1 vs v2 ({n} packages)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, n + max(1, int(n * 0.18)))
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}/{n}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_dir / "v1_vs_v2_chart.png")
    plt.close(fig)
    print(f"\nSaved results to: {out_dir}/evaluation_results.csv, v1_vs_v2_chart.png, and comparisons/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ExpiryGuard v1 vs v2")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_synthetic"))
    parser.add_argument("--ref-date", type=str, default=date.today().isoformat())
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    ref = datetime.strptime(args.ref_date, "%Y-%m-%d").date()
    evaluate_dataset(args.data_dir, ref, args.out_dir)


if __name__ == "__main__":
    main()
