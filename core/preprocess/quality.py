from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class QualityResult:
    passed: bool
    warnings: List[str]
    blur_score: float
    overexposed_ratio: float
    width: int
    height: int


def laplacian_variance(image_gray: np.ndarray) -> float:
    return float(cv2.Laplacian(image_gray, cv2.CV_64F).var())


def overexposed_pixel_ratio(image_gray: np.ndarray, threshold: int = 245) -> float:
    saturated = np.sum(image_gray >= threshold)
    total = image_gray.size
    return float(saturated / total)


def assess_quality(
    image_bgr: np.ndarray,
    min_width: int,
    min_height: int,
    min_laplacian_var: float,
    max_overexposed_ratio: float,
) -> QualityResult:
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    blur_score = laplacian_variance(gray)
    over_ratio = overexposed_pixel_ratio(gray)

    warnings: List[str] = []
    if w < min_width or h < min_height:
        warnings.append("low_quality_resolution")
    if blur_score < min_laplacian_var:
        warnings.append("low_quality_blur")
    if over_ratio > max_overexposed_ratio:
        warnings.append("low_quality_glare")

    return QualityResult(
        passed=len(warnings) == 0,
        warnings=warnings,
        blur_score=blur_score,
        overexposed_ratio=over_ratio,
        width=w,
        height=h,
    )
