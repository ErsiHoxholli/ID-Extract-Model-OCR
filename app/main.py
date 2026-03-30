import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.config import CONFIG
from app.schemas import ExtractResponse, FieldValue, ProcessingMs
from core.extract.confidence import overall_confidence
from core.extract.idcard_rules import extract_id_card
from core.extract.passport_mrz import crop_mrz_region, extract_passport
from core.ocr.paddle import OCRToken, PaddleOCRWrapper
from core.preprocess.normalize import normalize_document
from core.preprocess.quality import assess_quality

app = FastAPI(title="KYC ID Reader", version="0.1.0")
ocr_engine = PaddleOCRWrapper(lang="en")


def _decode_image(image_bytes: bytes) -> np.ndarray:
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image")
    return image


def _empty_response(document_type: str, warnings: List[str], processing: ProcessingMs) -> ExtractResponse:
    return ExtractResponse(
        document_type=document_type, side="unknown", fields={}, overall_confidence=0.0, warnings=warnings, processing_ms=processing
    )


def _enhance_for_mrz(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Normalize text contrast in low-light / low-resolution captures.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    bw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        12,
    )
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


@app.get("/health")
def health() -> Dict[str, object]:
    payload: Dict[str, object] = {"status": "ok", "ocr_available": ocr_engine.available}
    if not ocr_engine.available:
        payload["ocr_error"] = ocr_engine.error_message
    return payload


@app.post("/debug/ocr")
async def debug_ocr(image: UploadFile = File(...)) -> Dict[str, object]:
    if not CONFIG.processing.debug_enabled:
        raise HTTPException(status_code=403, detail="Debug endpoint disabled")

    raw = await image.read()
    img = _decode_image(raw)
    norm, meta = normalize_document(img, target_width=CONFIG.processing.resize_width)
    tokens = ocr_engine.run(norm)
    inspect = ocr_engine.inspect(norm)
    return {
        "meta": meta,
        "tokens": [
            {"text": t.text, "bbox": t.bbox, "confidence": round(t.confidence, 4)}
            for t in tokens
        ],
        "ocr_inspect": inspect,
    }


@app.post("/extract", response_model=ExtractResponse)
async def extract(
    document_type: str = Form(...),
    image_front: UploadFile = File(...),
    image_back: Optional[UploadFile] = File(default=None),
) -> ExtractResponse:
    if document_type not in {"id_card", "passport"}:
        raise HTTPException(status_code=400, detail="document_type must be 'id_card' or 'passport'")

    t0 = time.perf_counter()
    raw_front = await image_front.read()

    try:
        front = _decode_image(raw_front)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    preprocess_start = time.perf_counter()
    normalized_front, normalize_meta = normalize_document(front, target_width=CONFIG.processing.resize_width)
    preprocess_ms = int((time.perf_counter() - preprocess_start) * 1000)

    quality = assess_quality(
        normalized_front,
        min_width=CONFIG.quality.min_width,
        min_height=CONFIG.quality.min_height,
        min_laplacian_var=CONFIG.quality.min_laplacian_var,
        max_overexposed_ratio=CONFIG.quality.max_overexposed_ratio,
    )

    warnings: List[str] = list(quality.warnings)
    if not ocr_engine.available:
        warnings.append("ocr_engine_unavailable")
        if ocr_engine.error_message:
            warnings.append(ocr_engine.error_message)

    ocr_start = time.perf_counter()
    front_tokens = ocr_engine.run(normalized_front)
    ocr_ms = int((time.perf_counter() - ocr_start) * 1000)

    extract_start = time.perf_counter()
    fields: Dict[str, FieldValue] = {}
    debug: Dict[str, object] = {
        "normalize": normalize_meta,
        "quality": {
            "blur_score": round(quality.blur_score, 4),
            "overexposed_ratio": round(quality.overexposed_ratio, 4),
            "width": quality.width,
            "height": quality.height,
        },
    }

    if document_type == "passport":
        mrz_img = crop_mrz_region(normalized_front, crop_ratio=CONFIG.processing.mrz_crop_ratio)
        mrz_tokens = ocr_engine.run(mrz_img)
        mrz_enhanced = _enhance_for_mrz(mrz_img)
        mrz_tokens_enhanced = ocr_engine.run(mrz_enhanced)
        mrz_tokens = mrz_tokens + mrz_tokens_enhanced

        y_cutoff = int(normalized_front.shape[0] * (1.0 - CONFIG.processing.mrz_crop_ratio))
        non_mrz_lines = [
            tok.text
            for tok in sorted(front_tokens, key=lambda tok: min(p[1] for p in tok.bbox))
            if min(p[1] for p in tok.bbox) < y_cutoff
        ]
        extraction = extract_passport(full_image_tokens=front_tokens, mrz_tokens=mrz_tokens, non_mrz_lines=non_mrz_lines)
        fields.update(extraction.fields)
        warnings.extend(extraction.warnings)
        debug["passport"] = {
            **extraction.debug,
            "mrz_token_count_raw": len(mrz_tokens_enhanced),
            "mrz_token_count_total": len(mrz_tokens),
        }
    else:
        extraction = extract_id_card(front_tokens)
        fields.update(extraction.fields)
        warnings.extend(extraction.warnings)

    extract_ms = int((time.perf_counter() - extract_start) * 1000)

    final_overall = overall_confidence(document_type, fields, CONFIG.critical_weights)
    if not quality.passed:
        final_overall = min(final_overall, 0.5)
    if final_overall < CONFIG.confidence.low_overall:
        warnings.append("low_overall_confidence_manual_review")

    total_ms = int((time.perf_counter() - t0) * 1000)
    response = ExtractResponse(
        document_type=document_type,
        side="front",
        fields=fields,
        overall_confidence=final_overall,
        warnings=warnings,
        processing_ms=ProcessingMs(preprocess=preprocess_ms, ocr=ocr_ms, extract=extract_ms, total=total_ms),
        debug=debug if CONFIG.processing.debug_enabled else None,
    )

    if image_back is not None:
        _ = await image_back.read()  # consumed intentionally; no persistence by policy.

    return response
