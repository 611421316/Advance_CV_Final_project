"""
ExpiryGuard — Expiry Date Scanner & Shelf-Life Alert Prototype
Built for NDHU Advanced Computer Vision Final Project (based on Week 13: Read text and codes).

Pipeline (Find -> Read -> Check):
  - v1 (Baseline): Raw photo -> PaddleOCR (via RapidOCR ONNX) -> naive Gregorian regex.
  - v2 (Improved): EXIF/HEIC-safe load -> multi-pass W02 preprocessing (CLAHE + sharpening
                   fallback) -> PaddleOCR -> smart date parser (Gregorian + Taiwan ROC years
                   110–125 + dot/slash/compact/month-name + OCR digit-confusion repair +
                   MFG vs EXP disambiguation) -> shelf-life triage + optional barcode decoding.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

try:
    import zxingcpp
except Exception:
    zxingcpp = None

from rapidocr_onnxruntime import RapidOCR

# Singleton OCR engine so Streamlit / evaluation does not reload ONNX weights repeatedly.
_OCR_ENGINE: Optional[RapidOCR] = None


def get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class OCRBox:
    text: str
    confidence: float
    box: List[List[float]]  # 4 corner points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]


@dataclass
class DateCandidate:
    parsed_date: date
    raw_text: str
    confidence: float
    box: List[List[float]]
    format_kind: str  # e.g. "gregorian_ymd", "roc_ymd", "gregorian_dmy", "month_name", "ym_only"
    is_mfg: bool = False
    is_exp_hint: bool = False


@dataclass
class BarcodeResult:
    format_name: str
    text: str
    points: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class ScanResult:
    version: str  # "v1" or "v2"
    filename: str
    expiry_date: Optional[date]
    days_left: Optional[int]
    status: str  # "EXPIRED", "URGENT", "SOON", "OK", "UNREADABLE"
    matched_text: str
    confidence: float
    format_kind: str
    preprocessing_used: str
    date_box: Optional[List[List[float]]] = None
    all_ocr_boxes: List[OCRBox] = field(default_factory=list)
    all_candidates: List[DateCandidate] = field(default_factory=list)
    barcodes: List[BarcodeResult] = field(default_factory=list)
    notes: str = ""


# ---------------------------------------------------------------------------
# Image loading & Week 02 preprocessing
# ---------------------------------------------------------------------------


def load_image_bgr(source: str | Path | Image.Image | np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Load an image (including iPhone HEIC and EXIF-rotated JPEGs) as BGR numpy array."""
    if isinstance(source, np.ndarray):
        img = source.copy()
    else:
        if isinstance(source, (str, Path)):
            pil_img = Image.open(source)
        else:
            pil_img = source
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def preprocess_clahe_sharpen(img_bgr: np.ndarray) -> np.ndarray:
    """W02 preprocessing: CLAHE on L-channel (LAB) + gentle unsharp mask for dim/shiny print."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    enh_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Gentle unsharp masking to help faint or dot-matrix inkjet dates
    blur = cv2.GaussianBlur(enh_bgr, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(enh_bgr, 1.5, blur, -0.5, 0)
    return sharpened


def preprocess_gray_contrast(img_bgr: np.ndarray) -> np.ndarray:
    """High-contrast grayscale + morphological close (connects faint dot-matrix dots slightly)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enh = clahe.apply(gray)
    # Slight dilation of dark ink (erode bright background) to connect inkjet dots
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    closed = cv2.erode(enh, kernel, iterations=1)
    return cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)


def run_ocr(img_bgr: np.ndarray) -> List[OCRBox]:
    """Run RapidOCR (PaddleOCR ONNX) and return structured OCRBox list."""
    engine = get_ocr_engine()
    result, _ = engine(img_bgr)
    boxes: List[OCRBox] = []
    if not result:
        return boxes
    for item in result:
        box_pts, text, score = item[0], str(item[1]).strip(), float(item[2])
        if text:
            boxes.append(OCRBox(text=text, confidence=score, box=box_pts))
    return boxes


def read_barcodes(img_bgr: np.ndarray) -> List[BarcodeResult]:
    """Optional W13 Part A: decode EAN-13 / QR / Code128 barcodes if visible."""
    if zxingcpp is None:
        return []
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    found = zxingcpp.read_barcodes(rgb)
    out: List[BarcodeResult] = []
    for b in found:
        if not b.valid or not b.text:
            continue
        pts = []
        if b.position is not None:
            for corner in (
                b.position.top_left,
                b.position.top_right,
                b.position.bottom_right,
                b.position.bottom_left,
            ):
                pts.append((int(corner.x), int(corner.y)))
        out.append(BarcodeResult(format_name=str(b.format), text=b.text, points=pts))
    return out


# ---------------------------------------------------------------------------
# Date parsing — v1 (naive baseline) vs v2 (smart parser)
# ---------------------------------------------------------------------------

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

EXP_KEYWORDS = (
    "EXP", "BB", "BBE", "BEST BEFORE", "USE BY",
    "有效", "保存期限", "保質期", "保质期", "此日期前", "賞味", "赏味", "食用期限", "到期",
)
MFG_KEYWORDS = (
    "MFG", "MFD", "PRD", "PROD",
    "製造", "制造", "生產", "生产", "出廠", "出厂",
)

MIN_VALID_YEAR = 2015
MAX_VALID_YEAR = 2035


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    if not (MIN_VALID_YEAR <= y <= MAX_VALID_YEAR):
        return None
    if not (1 <= m <= 12):
        return None
    last_day = calendar.monthrange(y, m)[1]
    if not (1 <= d <= last_day):
        return None
    return date(y, m, d)


def _repair_digit_token(token: str) -> str:
    """Fix common OCR letter/digit confusions inside numeric date segments."""
    trans = str.maketrans({
        "O": "0", "o": "0", "Q": "0", "D": "0",
        "I": "1", "l": "1", "|": "1",
        "Z": "2",
        "S": "5", "s": "5",
        "B": "8",
    })
    return token.translate(trans)


def parse_dates_v1(ocr_boxes: List[OCRBox]) -> List[DateCandidate]:
    """
    v1 Baseline parser:
    Only matches strict 4-digit Gregorian YYYY-MM-DD / YYYY.MM.DD / YYYY/MM/DD.
    Does NOT handle Taiwan ROC years (115.12.31), DD.MM.YYYY, YYYYMMDD, OCR typos, or MFG vs EXP.
    """
    pattern = re.compile(r"(?<!\d)(20\d{2})[-./](\d{1,2})[-./](\d{1,2})(?!\d)")
    candidates: List[DateCandidate] = []
    for ob in ocr_boxes:
        for m in pattern.finditer(ob.text):
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            dt = _safe_date(y, mo, d)
            if dt is not None:
                candidates.append(
                    DateCandidate(
                        parsed_date=dt,
                        raw_text=ob.text,
                        confidence=ob.confidence,
                        box=ob.box,
                        format_kind="gregorian_ymd",
                    )
                )
    return candidates


def _extract_candidates_from_text(text: str, conf: float, box: List[List[float]]) -> List[DateCandidate]:
    """Extract all plausible date candidates from a single OCR text line (v2)."""
    upper = text.upper()
    is_mfg = any(k in upper for k in MFG_KEYWORDS)
    is_exp = any(k in upper for k in EXP_KEYWORDS)

    # Normalize Chinese date separators: 2027年06月03日 -> 2027-06-03, 民國115年12月31日 -> 115-12-31
    norm = re.sub(r"[年月]", "-", upper)
    norm = re.sub(r"[日號号]", " ", norm)
    norm = re.sub(r"(民國|民国|西元|公元)", " ", norm)

    # Repair OCR digit confusions ONLY when adjacent to actual digits (so 'BB' or 'EXP' stay intact)
    repaired = re.sub(
        r"(?<=\d)[OoIl|Ss]|[OoIl|Ss](?=\d)",
        lambda m: _repair_digit_token(m.group(0)),
        norm,
    )

    found: List[DateCandidate] = []

    # 1. Gregorian YYYY[-./ ]MM[-./ ]DD
    for m in re.finditer(r"(?<!\d)(20\d{2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)", repaired):
        dt = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if dt:
            found.append(DateCandidate(dt, text, conf, box, "gregorian_ymd", is_mfg, is_exp))

    # 1b. Taiwan supermarket fresh-food scale labels: YYYY.MM.DD immediately followed by 4-digit PLU code
    # e.g., "2026.12.230701" -> 2026-12-23 (PLU 0701), "2027.3.43292" -> 2027-03-04 (PLU 3292)
    for m in re.finditer(r"(?<!\d)(20\d{2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(\d{4})(?!\d)", repaired):
        y, mo, d_str = int(m.group(1)), int(m.group(2)), m.group(3)
        dt = _safe_date(y, mo, int(d_str))
        if dt is None and len(d_str) == 2:
            dt = _safe_date(y, mo, int(d_str[0]))
        if dt:
            found.append(DateCandidate(dt, text, conf, box, "taiwan_scale_plu", is_mfg, is_exp))

    # 1c. Space-separated Gregorian YYYY MM DD (e.g. "2026 12 29" on drink cartons)
    if not found:
        for m in re.finditer(r"(?<!\d)(20\d{2})\s+(\d{1,2})\s+(\d{1,2})(?!\d)", repaired):
            dt = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if dt:
                found.append(DateCandidate(dt, text, conf, box, "space_ymd", is_mfg, is_exp))

    # 2. Taiwan ROC year: 110–125 (2021–2036), e.g. 115.12.31 or 115/06/15 or 115-06-15
    for m in re.finditer(r"(?<!\d)(1[12]\d)\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)", repaired):
        roc_y = int(m.group(1))
        if 110 <= roc_y <= 125:
            dt = _safe_date(roc_y + 1911, int(m.group(2)), int(m.group(3)))
            if dt:
                found.append(DateCandidate(dt, text, conf, box, "roc_ymd", is_mfg, is_exp))

    # 3. DD[-./]MM[-./]YYYY (common on European / imported snacks)
    for m in re.finditer(r"(?<!\d)(\d{1,2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(20\d{2})(?!\d)", repaired):
        dt = _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if dt:
            found.append(DateCandidate(dt, text, conf, box, "gregorian_dmy", is_mfg, is_exp))

    # 4. Compact 8-digit YYYYMMDD (very common on Taiwan/Japan/Korea packaging)
    for m in re.finditer(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", repaired):
        dt = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if dt:
            found.append(DateCandidate(dt, text, conf, box, "compact_yyyymmdd", is_mfg, is_exp))

    # 5. Compact 7-digit Taiwan ROC YYYMMDD (e.g. 1151231)
    for m in re.finditer(r"(?<!\d)(1[12]\d)(\d{2})(\d{2})(?!\d)", repaired):
        roc_y = int(m.group(1))
        if 110 <= roc_y <= 125:
            dt = _safe_date(roc_y + 1911, int(m.group(2)), int(m.group(3)))
            if dt:
                found.append(DateCandidate(dt, text, conf, box, "compact_roc_yyymmdd", is_mfg, is_exp))

    # 6. Month name formats: "15 JUN 2027", "JUN 15 2027", "JUN 2027"
    mon_pat = "|".join(MONTH_MAP.keys())
    for m in re.finditer(rf"(?<!\d)(\d{{1,2}})\s*[-./ ]?\s*({mon_pat})\s*[-./, ]?\s*(20\d{{2}})(?!\d)", upper):
        dt = _safe_date(int(m.group(3)), MONTH_MAP[m.group(2)], int(m.group(1)))
        if dt:
            found.append(DateCandidate(dt, text, conf, box, "month_name_dmy", is_mfg, is_exp))
    for m in re.finditer(rf"\b({mon_pat})\s*[-./ ]?\s*(\d{{1,2}})\s*[-./, ]?\s*(20\d{{2}})(?!\d)", upper):
        dt = _safe_date(int(m.group(3)), MONTH_MAP[m.group(1)], int(m.group(2)))
        if dt:
            found.append(DateCandidate(dt, text, conf, box, "month_name_mdy", is_mfg, is_exp))

    # 7. Two-digit year YY.MM.DD or DD.MM.YY (e.g. 21.03.18 or 10.01.21)
    if is_exp or is_mfg or not found:
        for m in re.finditer(r"(?<!\d)(1[89]|2\d|3[0-5])\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)", repaired):
            dt = _safe_date(2000 + int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if dt:
                found.append(DateCandidate(dt, text, conf, box, "short_ymd", is_mfg, is_exp))
        for m in re.finditer(r"(?<!\d)(\d{1,2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(1[89]|2\d|3[0-5])(?!\d)", repaired):
            d_val, m_val, y_val = int(m.group(1)), int(m.group(2)), int(m.group(3))
            # Avoid duplicating unambiguous YYYY-like or YY.MM.DD already matched
            dt = _safe_date(2000 + y_val, m_val, d_val)
            if dt:
                found.append(DateCandidate(dt, text, conf, box, "short_dmy", is_mfg, is_exp))

    # 8. Month + Year only (YYYY.MM or MM/YYYY or JUN 2027) -> default to last day of month
    if not found:
        for m in re.finditer(r"(?<!\d)(20\d{2})\s*[-./]\s*(\d{1,2})(?!\d)", repaired):
            y, mo = int(m.group(1)), int(m.group(2))
            if MIN_VALID_YEAR <= y <= MAX_VALID_YEAR and 1 <= mo <= 12:
                dt = date(y, mo, calendar.monthrange(y, mo)[1])
                found.append(DateCandidate(dt, text, conf, box, "ym_only", is_mfg, is_exp))
        for m in re.finditer(r"(?<!\d)(\d{1,2})\s*[-./]\s*(20\d{2})(?!\d)", repaired):
            mo, y = int(m.group(1)), int(m.group(2))
            if MIN_VALID_YEAR <= y <= MAX_VALID_YEAR and 1 <= mo <= 12:
                dt = date(y, mo, calendar.monthrange(y, mo)[1])
                found.append(DateCandidate(dt, text, conf, box, "my_only", is_mfg, is_exp))
        for m in re.finditer(rf"\b({mon_pat})\s*[-./ ]?\s*(20\d{{2}})(?!\d)", upper):
            mo, y = MONTH_MAP[m.group(1)], int(m.group(2))
            if MIN_VALID_YEAR <= y <= MAX_VALID_YEAR:
                dt = date(y, mo, calendar.monthrange(y, mo)[1])
                found.append(DateCandidate(dt, text, conf, box, "month_name_my", is_mfg, is_exp))

    return found


def parse_dates_v2(ocr_boxes: List[OCRBox]) -> List[DateCandidate]:
    """
    v2 Smart parser:
    - Extracts candidates from each line (with ROC year, compact, DMY, month-name, OCR typo repair).
    - Also checks adjacent OCR lines so a split label ("EXP" on line i, "2027.06.03" on line i+1)
      inherits the EXP/MFG context!
    """
    candidates: List[DateCandidate] = []
    for idx, ob in enumerate(ocr_boxes):
        prev_upper = ocr_boxes[idx - 1].text.upper() if idx > 0 else ""
        cands = _extract_candidates_from_text(ob.text, ob.confidence, ob.box)
        for c in cands:
            if not c.is_exp_hint and any(k in prev_upper for k in EXP_KEYWORDS):
                c.is_exp_hint = True
            if not c.is_mfg and any(k in prev_upper for k in MFG_KEYWORDS):
                c.is_mfg = True
            candidates.append(c)

    # Deduplicate by (date, box_text) keeping highest confidence
    dedup: dict[Tuple[date, str], DateCandidate] = {}
    for c in candidates:
        key = (c.parsed_date, c.raw_text)
        if key not in dedup or c.confidence > dedup[key].confidence:
            dedup[key] = c
    return list(dedup.values())


def select_best_expiry_candidate(candidates: List[DateCandidate]) -> Optional[DateCandidate]:
    """
    Choose the most likely EXPIRY date among candidates:
    1. Prefer candidates explicitly tagged with EXP/有效/BB and NOT tagged MFG/製造.
    2. If multiple dates appear (e.g. both MFG and EXP on one jar), the later date is EXP.
    """
    if not candidates:
        return None
    non_mfg = [c for c in candidates if not c.is_mfg]
    pool = non_mfg if non_mfg else candidates

    exp_explicit = [c for c in pool if c.is_exp_hint]
    if exp_explicit:
        return max(exp_explicit, key=lambda c: (c.parsed_date, c.confidence))

    # If multiple unlabeled dates exist (common when MFG and EXP are printed without keywords),
    # the later date is almost always the expiry date.
    return max(pool, key=lambda c: (c.parsed_date, c.confidence))


def classify_shelf_life(expiry_dt: Optional[date], reference_date: Optional[date] = None) -> Tuple[Optional[int], str]:
    """Compute days_left and triage status: EXPIRED / URGENT / SOON / OK / UNREADABLE."""
    if expiry_dt is None:
        return None, "UNREADABLE"
    ref = reference_date or date.today()
    days = (expiry_dt - ref).days
    if days < 0:
        return days, "EXPIRED"
    if days <= 7:
        return days, "URGENT"
    if days <= 30:
        return days, "SOON"
    return days, "OK"


# ---------------------------------------------------------------------------
# End-to-end scanners: v1 vs v2
# ---------------------------------------------------------------------------


def scan_image_v1(
    source: str | Path | Image.Image | np.ndarray,
    filename: str = "image",
    reference_date: Optional[date] = None,
) -> Tuple[ScanResult, np.ndarray]:
    """Baseline v1: raw image -> OCR -> naive YYYY-MM-DD regex (picks first match)."""
    img_bgr = load_image_bgr(source)
    ocr_boxes = run_ocr(img_bgr)
    candidates = parse_dates_v1(ocr_boxes)
    chosen = candidates[0] if candidates else None

    exp_dt = chosen.parsed_date if chosen else None
    days_left, status = classify_shelf_life(exp_dt, reference_date)

    res = ScanResult(
        version="v1",
        filename=filename,
        expiry_date=exp_dt,
        days_left=days_left,
        status=status,
        matched_text=chosen.raw_text if chosen else "",
        confidence=chosen.confidence if chosen else 0.0,
        format_kind=chosen.format_kind if chosen else "none",
        preprocessing_used="raw",
        date_box=chosen.box if chosen else None,
        all_ocr_boxes=ocr_boxes,
        all_candidates=candidates,
        notes="" if chosen else "No strict YYYY-MM-DD date found",
    )
    return res, img_bgr


def scan_image_v2(
    source: str | Path | Image.Image | np.ndarray,
    filename: str = "image",
    reference_date: Optional[date] = None,
    decode_barcodes: bool = True,
) -> Tuple[ScanResult, np.ndarray]:
    """
    Improved v2 (ExpiryGuard):
    - Pass 1: Raw image + smart parser (Gregorian, ROC 115, compact, DMY, month names, MFG vs EXP).
    - Pass 2 (fallback if Pass 1 finds nothing or low confidence < 0.70):
      W02 CLAHE + unsharp mask preprocessing.
    - Pass 3 (fallback if still nothing):
      High-contrast grayscale + morphological dot-joining for faint inkjet print.
    - Optional barcode reading (W13 Part A).
    """
    img_bgr = load_image_bgr(source)
    barcodes = read_barcodes(img_bgr) if decode_barcodes else []

    passes = [
        ("raw", img_bgr),
        ("clahe_sharpen", None),
        ("gray_dot_join", None),
    ]

    best_chosen: Optional[DateCandidate] = None
    best_boxes: List[OCRBox] = []
    best_cands: List[DateCandidate] = []
    best_prep = "raw"

    for prep_name, prep_img in passes:
        if prep_img is None:
            if prep_name == "clahe_sharpen":
                prep_img = preprocess_clahe_sharpen(img_bgr)
            else:
                prep_img = preprocess_gray_contrast(img_bgr)

        ocr_boxes = run_ocr(prep_img)
        cands = parse_dates_v2(ocr_boxes)
        chosen = select_best_expiry_candidate(cands)

        if prep_name == "raw":
            best_boxes = ocr_boxes

        if chosen is not None:
            if best_chosen is None or chosen.confidence > best_chosen.confidence + 0.05:
                best_chosen = chosen
                best_boxes = ocr_boxes
                best_cands = cands
                best_prep = prep_name
            # Stop early if we already have a confident reading
            if best_chosen.confidence >= 0.80:
                break

    exp_dt = best_chosen.parsed_date if best_chosen else None
    days_left, status = classify_shelf_life(exp_dt, reference_date)

    note_parts = []
    if best_chosen is None:
        note_parts.append("No valid expiry date detected — manual check needed")
    elif best_chosen.format_kind.startswith("roc"):
        note_parts.append("Converted Taiwan ROC year (+1911)")
    if len(best_cands) > 1:
        note_parts.append(f"Selected expiry from {len(best_cands)} dates on package")

    res = ScanResult(
        version="v2",
        filename=filename,
        expiry_date=exp_dt,
        days_left=days_left,
        status=status,
        matched_text=best_chosen.raw_text if best_chosen else "",
        confidence=best_chosen.confidence if best_chosen else 0.0,
        format_kind=best_chosen.format_kind if best_chosen else "none",
        preprocessing_used=best_prep,
        date_box=best_chosen.box if best_chosen else None,
        all_ocr_boxes=best_boxes,
        all_candidates=best_cands,
        barcodes=barcodes,
        notes="; ".join(note_parts),
    )
    return res, img_bgr


# ---------------------------------------------------------------------------
# Visualization for Demo & Report
# ---------------------------------------------------------------------------

STATUS_COLORS_BGR = {
    "EXPIRED": (40, 40, 220),     # Red
    "URGENT": (0, 100, 255),      # Orange-Red
    "SOON": (0, 190, 235),        # Amber / Yellow
    "OK": (50, 175, 60),          # Green
    "UNREADABLE": (130, 130, 130),# Gray
}


def draw_annotated_image(img_bgr: np.ndarray, result: ScanResult, show_all_ocr: bool = True) -> np.ndarray:
    """Draw OCR boxes, highlighted expiry date box, barcode boxes, and a top status banner."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Draw all detected OCR boxes subtly in light blue-gray
    if show_all_ocr:
        for ob in result.all_ocr_boxes:
            pts = np.array(ob.box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(200, 180, 120), thickness=1)

    # 2. Draw barcodes in green (matching W13 slide 18: codes in green)
    for bc in result.barcodes:
        if bc.points:
            pts = np.array(bc.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(40, 200, 40), thickness=2)
            x0, y0 = bc.points[0]
            cv2.putText(
                vis, f"CODE: {bc.text}", (max(5, x0), max(22, y0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 200, 40), 2, cv2.LINE_AA,
            )

    # 3. Highlight the selected expiry date box prominently
    color = STATUS_COLORS_BGR.get(result.status, (128, 128, 128))
    if result.date_box is not None:
        pts = np.array(result.date_box, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=4)
        x0 = int(min(p[0] for p in result.date_box))
        y0 = int(min(p[1] for p in result.date_box))
        tag = f"EXP: {result.expiry_date.isoformat()} ({result.confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ty = max(th + 10, y0 - 8)
        cv2.rectangle(vis, (max(0, x0), ty - th - 6), (min(w, x0 + tw + 10), ty + 4), color, -1)
        cv2.putText(
            vis, tag, (max(4, x0 + 5), ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )

    # 4. Top summary banner
    banner_h = max(44, int(h * 0.075))
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = color
    if result.expiry_date is not None and result.days_left is not None:
        if result.days_left < 0:
            day_str = f"EXPIRED {-result.days_left}d ago"
        elif result.days_left == 0:
            day_str = "EXPIRES TODAY"
        else:
            day_str = f"{result.days_left} days left"
        headline = f"[{result.version.upper()}] {result.status} | EXP {result.expiry_date.isoformat()} | {day_str}"
    else:
        headline = f"[{result.version.upper()}] UNREADABLE — Manual check required"

    font_scale = max(0.55, min(1.0, w / 950.0))
    cv2.putText(
        banner, headline, (14, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return np.vstack([banner, vis])
