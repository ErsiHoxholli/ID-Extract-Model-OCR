import argparse
import json
from pathlib import Path
from typing import Dict, List


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def convert_label_studio_task(task: dict) -> List[dict]:
    """
    Expected minimal shape per task:
    {
      "tokens": [{"text": "...", "bbox": [[x,y],...]}],
      "labels": [{"token_index": 0, "field": "surname"}]
    }
    """
    tokens = task.get("tokens", [])
    labels = {row["token_index"]: row["field"] for row in task.get("labels", []) if "token_index" in row and "field" in row}
    rows = []
    for i, tok in enumerate(tokens):
        rows.append(
            {
                "text": tok.get("text", ""),
                "bbox": tok.get("bbox", []),
                "label": labels.get(i, "O"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare OCR token dataset for KIE training")
    parser.add_argument("--input", required=True, help="Input Label Studio export (json list)")
    parser.add_argument("--out", required=True, help="Output JSONL file")
    args = parser.parse_args()

    data = load_json(Path(args.input))
    if not isinstance(data, list):
        raise SystemExit("Input must be a JSON array of tasks")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for task in data:
            for row in convert_label_studio_task(task):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1

    print(f"Prepared {count} token rows -> {out_path}")


if __name__ == "__main__":
    main()
