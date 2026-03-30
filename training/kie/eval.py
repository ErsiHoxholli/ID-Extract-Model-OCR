import argparse
import json
from pathlib import Path


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate lightweight KIE baseline")
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", required=True)
    args = parser.parse_args()

    model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    token_to_label = model.get("token_to_label", {})

    total = 0
    correct = 0
    dangerous_total = 0
    dangerous_wrong = 0
    dangerous_fields = {"personal_no", "passport_no", "date_of_birth"}

    for row in load_jsonl(Path(args.test)):
        token = row.get("text", "").strip().upper()
        gold = row.get("label", "O")
        pred = token_to_label.get(token, "O")
        total += 1
        if pred == gold:
            correct += 1

        if gold in dangerous_fields:
            dangerous_total += 1
            if pred != gold:
                dangerous_wrong += 1

    acc = correct / total if total else 0.0
    dangerous_error = dangerous_wrong / dangerous_total if dangerous_total else 0.0

    print(json.dumps({
        "token_exact_match": round(acc, 4),
        "dangerous_error_rate": round(dangerous_error, 4),
        "samples": total,
    }, indent=2))


if __name__ == "__main__":
    main()
