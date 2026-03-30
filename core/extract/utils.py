import re
from datetime import date
from typing import Iterable, List, Optional, Tuple

from core.ocr.paddle import OCRToken


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_upper_ascii(text: str) -> str:
    return normalize_whitespace(text).upper()


def safe_find_after_anchor(lines: List[str], anchors: Iterable[str]) -> Optional[str]:
    normalized = [normalize_upper_ascii(line) for line in lines]
    anchor_set = [normalize_upper_ascii(a) for a in anchors]

    for idx, line in enumerate(normalized):
        for anchor in anchor_set:
            # Require anchor to be a standalone token to avoid collisions,
            # e.g. "NAME" matching inside "SURNAME".
            pattern = rf"(^|[^A-Z0-9]){re.escape(anchor)}([^A-Z0-9]|$)"
            match = re.search(pattern, line)
            if match:
                raw = lines[idx]
                # Use the exact matched anchor span for robust slicing.
                anchor_start = match.start() + (1 if match.group(1) else 0)
                anchor_end = anchor_start + len(anchor)
                tail = raw[anchor_end:].strip(" :-")
                if tail:
                    return tail
                if idx + 1 < len(lines):
                    return lines[idx + 1].strip()
    return None


def regex_find(lines: List[str], pattern: str) -> Optional[str]:
    rx = re.compile(pattern)
    for line in lines:
        match = rx.search(line)
        if match:
            return match.group(0)
    return None


def parse_date_flexible(value: str) -> Optional[date]:
    value = value.strip()
    patterns = ["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%y%m%d"]
    for fmt in patterns:
        try:
            dt = __import__("datetime").datetime.strptime(value, fmt)
            return dt.date()
        except ValueError:
            continue
    return None


def token_centroid(token: OCRToken) -> Tuple[float, float]:
    xs = [p[0] for p in token.bbox]
    ys = [p[1] for p in token.bbox]
    return sum(xs) / len(xs), sum(ys) / len(ys)
