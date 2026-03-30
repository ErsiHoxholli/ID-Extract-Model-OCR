from typing import Optional, Tuple

import cv2
import numpy as np


def resize_keep_aspect(image: np.ndarray, target_width: int = 1400) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= target_width:
        return image
    scale = target_width / float(w)
    return cv2.resize(image, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def perspective_warp(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_quad_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = max(int(height_a), int(height_b))

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype="float32",
    )
    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, m, (max_w, max_h))
    return warped


def find_document_contour(image_gray: np.ndarray, min_area_ratio: float = 0.2) -> Optional[np.ndarray]:
    blur = cv2.GaussianBlur(image_gray, (5, 5), 0)
    edges = cv2.Canny(blur, 70, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    image_area = float(image_gray.shape[0] * image_gray.shape[1])
    for contour in contours:
        area = cv2.contourArea(contour)
        if image_area <= 0 or (area / image_area) < min_area_ratio:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


def auto_rotate_upright(image: np.ndarray) -> np.ndarray:
    # Do not force orientation by aspect ratio.
    # Passport identity pages are commonly portrait and rotating them to landscape
    # can suppress OCR text detection.
    return image


def normalize_document(image_bgr: np.ndarray, target_width: int = 1400) -> Tuple[np.ndarray, dict]:
    image = resize_keep_aspect(image_bgr, target_width=target_width)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    contour = find_document_contour(gray)
    warped = image
    contour_found = False
    warp_rejected = False
    if contour is not None:
        candidate = perspective_warp(image, contour)
        ch, cw = candidate.shape[:2]
        ih, iw = image.shape[:2]
        # Reject clearly invalid warps (tiny outputs from bad contour picks).
        if ch >= int(ih * 0.45) and cw >= int(iw * 0.45):
            warped = candidate
            contour_found = True
        else:
            warp_rejected = True

    upright = auto_rotate_upright(warped)
    metadata = {
        "contour_found": contour_found,
        "warp_rejected": warp_rejected,
        "input_shape": list(image_bgr.shape),
        "normalized_shape": list(upright.shape),
    }
    return upright, metadata
