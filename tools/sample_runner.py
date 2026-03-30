import argparse
import json
from pathlib import Path

import cv2

from core.extract.idcard_rules import extract_id_card
from core.extract.passport_mrz import crop_mrz_region, extract_passport
from core.ocr.paddle import PaddleOCRWrapper
from core.preprocess.normalize import normalize_document


def process_image(image_path: Path, document_type: str, ocr: PaddleOCRWrapper) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        return {"file": image_path.name, "error": "unable_to_read"}

    norm, _ = normalize_document(image)
    tokens = ocr.run(norm)

    if document_type == "passport":
        mrz = crop_mrz_region(norm)
        mrz_tokens = ocr.run(mrz)
        non_mrz_lines = [t.text for t in tokens]
        result = extract_passport(tokens, mrz_tokens, non_mrz_lines)
        return {
            "file": image_path.name,
            "document_type": "passport",
            "fields": {k: v.model_dump() for k, v in result.fields.items()},
            "warnings": result.warnings,
        }

    result = extract_id_card(tokens)
    return {
        "file": image_path.name,
        "document_type": "id_card",
        "fields": {k: v.model_dump() for k, v in result.fields.items()},
        "warnings": result.warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extraction on folder and dump JSON")
    parser.add_argument("folder")
    parser.add_argument("--document-type", choices=["passport", "id_card"], required=True)
    parser.add_argument("--out", default="sample_results.json")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        raise SystemExit(f"Folder does not exist: {folder}")

    ocr = PaddleOCRWrapper(lang="en")
    rows = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        rows.append(process_image(path, args.document_type, ocr))

    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
