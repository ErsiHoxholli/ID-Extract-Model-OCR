from dataclasses import dataclass, field
import os
from typing import Dict


@dataclass(frozen=True)
class QualityThresholds:
    min_width: int = 900
    min_height: int = 600
    min_laplacian_var: float = 80.0
    max_overexposed_ratio: float = 0.08


@dataclass(frozen=True)
class ConfidenceThresholds:
    low_overall: float = 0.70
    weak_field: float = 0.75


@dataclass(frozen=True)
class ProcessingConfig:
    resize_width: int = 1400
    mrz_crop_ratio: float = 0.28
    debug_enabled: bool = os.getenv("KYC_DEBUG_ENABLED", "0").lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class AppConfig:
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    confidence: ConfidenceThresholds = field(default_factory=ConfidenceThresholds)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    critical_weights: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "passport": {
                "passport_no": 3.0,
                "date_of_birth": 2.5,
                "date_of_expiry": 2.5,
                "surname": 1.5,
                "name": 1.5,
                "personal_no": 2.0,
            },
            "id_card": {
                "personal_no": 3.0,
                "date_of_expiry": 2.5,
                "surname": 2.0,
                "name": 2.0,
                "card_no": 2.0,
            },
        }
    )


CONFIG = AppConfig()
