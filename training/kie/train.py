import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lightweight KIE baseline")
    parser.add_argument("--train", required=True, help="Prepared train JSONL")
    parser.add_argument("--model-out", required=True, help="Output model JSON path")
    args = parser.parse_args()

    label_counts = Counter()
    token_label_counts: Dict[str, Counter] = defaultdict(Counter)

    for row in load_jsonl(Path(args.train)):
        token = row.get("text", "").strip().upper()
        label = row.get("label", "O")
        label_counts[label] += 1
        if token:
            token_label_counts[token][label] += 1

    prior = {k: v / max(1, sum(label_counts.values())) for k, v in label_counts.items()}
    lexicon = {tok: cnt.most_common(1)[0][0] for tok, cnt in token_label_counts.items()}

    model = {
        "type": "lexicon_baseline",
        "label_prior": prior,
        "token_to_label": lexicon,
    }

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Saved model to {out}")


if __name__ == "__main__":
    main()
