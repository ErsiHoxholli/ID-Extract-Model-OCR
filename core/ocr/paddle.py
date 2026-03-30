from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

import cv2
import numpy as np


@dataclass
class OCRToken:
    text: str
    bbox: List[List[float]]
    confidence: float


class PaddleOCRWrapper:
    def __init__(self, lang: str = "en", use_angle_cls: bool = True):
        self._ocr = None
        self.available = False
        self.error_message: Optional[str] = None
        try:
            from paddleocr import PaddleOCR  # type: ignore

            # Keep constructor compatible with PaddleOCR 3.x.
            self._ocr = PaddleOCR(use_angle_cls=use_angle_cls, lang=lang)
            self.available = True
            self.error_message = None
        except Exception as exc:
            self._ocr = None
            self.available = False
            self.error_message = f"paddleocr_init_failed: {exc.__class__.__name__}: {exc}"

    def run(self, image_bgr: np.ndarray) -> List[OCRToken]:
        if not self.available or self._ocr is None:
            return []

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        attempts = [
            ("ocr_bgr", lambda: self._ocr.ocr(image_bgr)),
            ("ocr_rgb", lambda: self._ocr.ocr(rgb)),
            ("predict_bgr", lambda: self._ocr.predict(image_bgr)),
            ("predict_rgb", lambda: self._ocr.predict(rgb)),
        ]

        for _, fn in attempts:
            try:
                result = fn()
            except Exception:
                continue
            tokens = _parse_result_tokens(result)
            if tokens:
                return tokens
        return []

    def inspect(self, image_bgr: np.ndarray) -> dict:
        """
        Returns lightweight diagnostics for troubleshooting parser/model mismatches.
        """
        if not self.available or self._ocr is None:
            return {"available": False, "error": self.error_message}

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        out = {"available": True, "attempts": []}
        attempts = [
            ("ocr_bgr", lambda: self._ocr.ocr(image_bgr)),
            ("ocr_rgb", lambda: self._ocr.ocr(rgb)),
            ("predict_bgr", lambda: self._ocr.predict(image_bgr)),
            ("predict_rgb", lambda: self._ocr.predict(rgb)),
        ]
        for name, fn in attempts:
            row = {"name": name, "ok": False, "result_type": None, "result_len": None, "tokens_len": 0, "sample": None, "error": None}
            try:
                result = fn()
                row["ok"] = True
                row["result_type"] = type(result).__name__
                if hasattr(result, "__len__"):
                    row["result_len"] = len(result)
                tokens = _parse_result_tokens(result)
                row["tokens_len"] = len(tokens)
                if hasattr(result, "__iter__"):
                    try:
                        first = next(iter(result), None)
                        norm = _normalize_prediction_item(first)
                        if isinstance(norm, dict):
                            row["sample_keys"] = sorted(list(norm.keys()))[:30]
                            row["has_dt_polys"] = "dt_polys" in norm
                            row["has_rec_text"] = "rec_text" in norm or "rec_texts" in norm
                            rec = norm.get("text_rec_res")
                            det = norm.get("text_det_res")
                            row["nested_text_rec_keys"] = sorted(list(rec.keys()))[:20] if isinstance(rec, dict) else None
                            row["nested_text_det_keys"] = sorted(list(det.keys()))[:20] if isinstance(det, dict) else None
                        row["sample"] = _safe_repr(first)
                    except Exception:
                        pass
            except Exception as exc:
                row["error"] = f"{exc.__class__.__name__}: {exc}"
            out["attempts"].append(row)
        return out


def _coerce_box(raw_poly: object) -> List[List[float]]:
    default = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    if raw_poly is None:
        return default
    try:
        arr = np.array(raw_poly, dtype=float)
    except Exception:
        return default
    if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] >= 2:
        pts = arr[:4, :2]
        return [[float(p[0]), float(p[1])] for p in pts]
    return default


def _normalize_prediction_item(item: Any) -> Any:
    if isinstance(item, dict):
        return item

    # PaddleOCR 3.x result object often has a `res` dict.
    if hasattr(item, "res"):
        res = getattr(item, "res")
        if isinstance(res, dict):
            return res

    # Some result objects support `to_dict`.
    to_dict = getattr(item, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    # Fallback: try object __dict__ for compatible keys.
    data = getattr(item, "__dict__", None)
    if isinstance(data, dict):
        return data

    return item


def _parse_result_tokens(result: Any) -> List[OCRToken]:
    tokens: List[OCRToken] = []
    if not result:
        return tokens

    # Parse PaddleOCR 2.x response: [[[box], [text, conf]], ...]
    if isinstance(result, list) and result and isinstance(result[0], list):
        lines = result[0]
        for line in lines:
            try:
                box, text_conf = line
                text, conf = text_conf
                text = (text or "").strip()
                if not text:
                    continue
                tokens.append(
                    OCRToken(
                        text=text,
                        bbox=[[float(pt[0]), float(pt[1])] for pt in box],
                        confidence=float(conf),
                    )
                )
            except Exception:
                continue
        return [token for token in tokens if token.text]

    # Parse list/iterable of PaddleOCR 3.x predictions.
    items: List[Any]
    if isinstance(result, list):
        items = result
    elif isinstance(result, Iterable):
        try:
            items = list(result)
        except Exception:
            return []
    else:
        return []

    for item in items:
        item = _normalize_prediction_item(item)
        if not isinstance(item, dict):
            continue
        texts = _first_present(
            item,
            [
                "rec_text",
                "rec_texts",
                "texts",
                "text",
            ],
        )
        scores = _first_present(
            item,
            [
                "rec_score",
                "rec_scores",
                "scores",
                "score",
            ],
        )
        polys = _first_present(
            item,
            [
                "dt_polys",
                "polys",
                "boxes",
                "dt_boxes",
            ],
        )

        # Nested layouts from some PaddleX/OCR pipeline variants.
        if texts is None and isinstance(item.get("text_rec_res"), dict):
            rec = item["text_rec_res"]
            texts = _first_present(rec, ["rec_text", "rec_texts", "texts", "text"])
            scores = _first_present(rec, ["rec_score", "rec_scores", "scores", "score"])
        if polys is None and isinstance(item.get("text_det_res"), dict):
            det = item["text_det_res"]
            polys = _first_present(det, ["dt_polys", "polys", "boxes", "dt_boxes"])

        # Normalize to list form for row-wise parsing.
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        if isinstance(scores, np.ndarray):
            scores = scores.tolist()
        if not isinstance(texts, list):
            texts = [texts]
        if not isinstance(scores, list):
            scores = [scores] * len(texts)
        if isinstance(polys, np.ndarray):
            polys = polys.tolist()
        if not isinstance(polys, list):
            polys = [None] * len(texts)

        size = max(len(texts), len(scores), len(polys))
        for i in range(size):
            raw_text = texts[i] if i < len(texts) else ""
            if raw_text is None:
                continue
            text = str(raw_text).strip()
            if text.lower() == "none" or not text:
                continue
            raw_score = scores[i] if i < len(scores) else 0.0
            try:
                conf = float(raw_score or 0.0)
            except Exception:
                conf = 0.0
            raw_poly = polys[i] if i < len(polys) else None
            box = _coerce_box(raw_poly)
            tokens.append(OCRToken(text=text, bbox=box, confidence=conf))

    return [token for token in tokens if token.text]


def _safe_repr(value: Any, max_len: int = 800) -> str:
    try:
        text = repr(value)
    except Exception:
        return "<repr_failed>"
    if len(text) > max_len:
        return text[:max_len] + "...<truncated>"
    return text


def _first_present(data: dict, keys: List[str]) -> Any:
    for key in keys:
        if key in data:
            return data.get(key)
    return None


def avg_ocr_confidence(tokens: List[OCRToken]) -> float:
    if not tokens:
        return 0.0
    return float(sum(t.confidence for t in tokens) / len(tokens))


def tokens_to_text_lines(tokens: List[OCRToken]) -> List[str]:
    ordered = sorted(tokens, key=lambda t: min(pt[1] for pt in t.bbox))
    return [token.text for token in ordered]
