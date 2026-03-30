import argparse

import cv2

from core.ocr.paddle import PaddleOCRWrapper
from core.preprocess.normalize import normalize_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw OCR boxes for quick QA")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--out", default="ocr_overlay.jpg", help="Output image path")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    norm, _ = normalize_document(image)
    ocr = PaddleOCRWrapper(lang="en")
    tokens = ocr.run(norm)

    canvas = norm.copy()
    for token in tokens:
        pts = [(int(p[0]), int(p[1])) for p in token.bbox]
        for i in range(len(pts)):
            cv2.line(canvas, pts[i], pts[(i + 1) % len(pts)], (0, 255, 0), 2)
        cv2.putText(canvas, token.text, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    cv2.imwrite(args.out, canvas)
    print(f"Wrote OCR overlay: {args.out}")


if __name__ == "__main__":
    main()
