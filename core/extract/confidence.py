from typing import Dict, Iterable, List

from app.schemas import FieldValue


def apply_validation_penalty(base_conf: float, is_valid: bool) -> float:
    if is_valid:
        return min(max(base_conf, 0.0), 1.0)
    return max(0.0, base_conf - 0.25)


def apply_heuristic_penalty(base_conf: float, heuristic_strength: str = "medium") -> float:
    if heuristic_strength == "strong":
        return min(1.0, base_conf)
    if heuristic_strength == "weak":
        return max(0.0, base_conf - 0.15)
    return max(0.0, base_conf - 0.05)


def overall_confidence(
    document_type: str,
    fields: Dict[str, FieldValue],
    weights: Dict[str, Dict[str, float]],
) -> float:
    if not fields:
        return 0.0

    doc_weights = weights.get(document_type, {})
    total = 0.0
    wsum = 0.0
    for key, field in fields.items():
        w = doc_weights.get(key, 1.0)
        total += field.confidence * w
        wsum += w
    if wsum == 0:
        return 0.0
    return round(total / wsum, 4)
