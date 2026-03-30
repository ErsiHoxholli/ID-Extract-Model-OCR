import re
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.schemas import FieldValue
from core.extract.confidence import apply_heuristic_penalty, apply_validation_penalty
from core.extract.utils import normalize_upper_ascii, regex_find, safe_find_after_anchor
from core.extract.validators import (
    normalize_sex,
    validate_date_of_birth,
    validate_date_of_expiry,
    validate_date_of_issue,
    validate_doc_number,
)
from core.ocr.paddle import OCRToken, avg_ocr_confidence


@dataclass
class ExtractionResult:
    fields: Dict[str, FieldValue] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    debug: Dict[str, object] = field(default_factory=dict)


@dataclass
class TokenInfo:
    text: str
    upper: str
    x: float
    y: float


def crop_mrz_region(image_bgr: np.ndarray, crop_ratio: float = 0.28) -> np.ndarray:
    h = image_bgr.shape[0]
    y0 = int(h * (1.0 - crop_ratio))
    return image_bgr[y0:, :]


def normalize_mrz_line(line: str) -> str:
    raw = normalize_upper_ascii(line).replace(" ", "")
    return re.sub(r"[^A-Z0-9<]", "", raw)


def _mrz_char_value(c: str) -> int:
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - ord("A") + 10
    if c == "<":
        return 0
    return 0


def compute_mrz_check_digit(field: str) -> str:
    weights = [7, 3, 1]
    s = 0
    for i, ch in enumerate(field):
        s += _mrz_char_value(ch) * weights[i % 3]
    return str(s % 10)


def _yyMMdd_to_iso(value: str, prefer_future: bool = False) -> Optional[str]:
    if not re.fullmatch(r"\d{6}", value):
        return None
    yy = int(value[:2])
    mm = int(value[2:4])
    dd = int(value[4:6])
    current_year = date.today().year
    candidates = []
    for century in (1900, 2000, 2100):
        try:
            candidates.append(date(century + yy, mm, dd))
        except ValueError:
            continue
    if not candidates:
        return None

    if prefer_future:
        future = [d for d in candidates if d >= date.today()]
        if future:
            # For expiry fields, prefer a *plausible* future date (e.g. within a
            # normal document validity horizon) to avoid mapping 2012 -> 2112.
            plausible_future = [d for d in future if (d - date.today()).days <= (30 * 365)]
            if plausible_future:
                return min(plausible_future, key=lambda d: (d - date.today()).days).isoformat()
        past = [d for d in candidates if d <= date.today()]
        if past:
            return max(past).isoformat()
    # For non-future fields (e.g. DOB), prefer a past date. The previous
    # "closest to current year" heuristic can incorrectly map 74 -> 2074.
    past = [d for d in candidates if d <= date.today()]
    if past:
        return max(past).isoformat()
    return min(candidates, key=lambda d: abs(d.year - current_year)).isoformat()


def parse_td3_mrz(line1: str, line2: str) -> Tuple[Dict[str, str], List[str]]:
    warnings: List[str] = []
    l1 = normalize_mrz_line(line1)
    l2 = normalize_mrz_line(line2)
    if len(l1) < 44:
        l1 = l1.ljust(44, "<")
    if len(l2) < 44:
        l2 = l2.ljust(44, "<")

    doc_type = l1[0]
    issuing_state = l1[2:5]
    names_raw = l1[5:44]
    name_parts = names_raw.split("<<")
    surname = name_parts[0].replace("<", " ").strip()
    given_name = " ".join(name_parts[1:]).replace("<", " ").strip()

    passport_no = l2[0:9]
    passport_no_cd = l2[9]
    nationality = l2[10:13]
    birth = l2[13:19]
    birth_cd = l2[19]
    sex = l2[20]
    expiry = l2[21:27]
    expiry_cd = l2[27]
    personal_no = l2[28:42].replace("<", "").strip()
    personal_no_cd = l2[42]
    composite_cd = l2[43]

    if compute_mrz_check_digit(passport_no) != passport_no_cd:
        warnings.append("mrz_passport_no_check_digit_failed")
    if compute_mrz_check_digit(birth) != birth_cd:
        warnings.append("mrz_date_of_birth_check_digit_failed")
    if compute_mrz_check_digit(expiry) != expiry_cd:
        warnings.append("mrz_date_of_expiry_check_digit_failed")
    if compute_mrz_check_digit(l2[0:10] + l2[13:20] + l2[21:43]) != composite_cd:
        warnings.append("mrz_composite_check_digit_failed")

    parsed = {
        "type": doc_type,
        "code": issuing_state,
        "passport_no": passport_no.replace("<", ""),
        "surname": surname,
        "name": given_name,
        "nationality": nationality,
        "date_of_birth": _yyMMdd_to_iso(birth, prefer_future=False) or "",
        "sex": "M" if sex == "M" else "F" if sex == "F" else sex,
        "date_of_expiry": _yyMMdd_to_iso(expiry, prefer_future=True) or "",
        "personal_no": personal_no,
    }
    if personal_no and compute_mrz_check_digit(l2[28:42]) != personal_no_cd:
        warnings.append("mrz_personal_no_check_digit_failed")

    return parsed, warnings


def _group_tokens_into_lines(tokens: List[OCRToken], y_tolerance: float = 18.0) -> List[str]:
    """
    Build OCR text lines from token-level detections by clustering on Y centroid.
    This is important for MRZ where OCR may return fragmented tokens.
    """
    if not tokens:
        return []

    entries = []
    seen = set()
    for token in tokens:
        xs = [p[0] for p in token.bbox]
        ys = [p[1] for p in token.bbox]
        key = (normalize_upper_ascii(token.text), int(round(sum(xs) / len(xs))), int(round(sum(ys) / len(ys))))
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "text": token.text,
                "x": sum(xs) / len(xs),
                "y": sum(ys) / len(ys),
                "conf": token.confidence,
            }
        )
    entries.sort(key=lambda e: (e["y"], e["x"]))

    groups: List[List[dict]] = []
    for item in entries:
        if not groups:
            groups.append([item])
            continue
        current_y = sum(x["y"] for x in groups[-1]) / len(groups[-1])
        if abs(item["y"] - current_y) <= y_tolerance:
            groups[-1].append(item)
        else:
            groups.append([item])

    lines: List[str] = []
    for group in groups:
        group_sorted = sorted(group, key=lambda x: x["x"])
        lines.append(" ".join(x["text"] for x in group_sorted).strip())
    return [line for line in lines if line]


def _expand_mrz_candidate(line: str) -> List[str]:
    s = normalize_mrz_line(line)
    if not s:
        return []
    out = []
    if len(s) < 44:
        out.append(s.ljust(44, "<"))
        return out
    if len(s) == 44:
        return [s]

    # Exact duplicated line case: 44 + 44.
    if len(s) == 88 and s[:44] == s[44:88]:
        return [s[:44]]

    # Common windows for noisy OCR concatenations.
    out.append(s[:44])
    out.append(s[-44:])
    mid = max(0, (len(s) - 44) // 2)
    out.append(s[mid : mid + 44])
    # Remove duplicates preserving order.
    dedup: List[str] = []
    seen = set()
    for item in out:
        if len(item) == 44 and item not in seen:
            dedup.append(item)
            seen.add(item)
    return dedup


def _token_infos(tokens: List[OCRToken]) -> List[TokenInfo]:
    out: List[TokenInfo] = []
    for tok in tokens:
        if not tok.text or not tok.text.strip():
            continue
        xs = [p[0] for p in tok.bbox]
        ys = [p[1] for p in tok.bbox]
        out.append(
            TokenInfo(
                text=tok.text.strip(),
                upper=normalize_upper_ascii(tok.text),
                x=sum(xs) / len(xs),
                y=sum(ys) / len(ys),
            )
        )
    return sorted(out, key=lambda t: (t.y, t.x))


def _find_anchors(infos: List[TokenInfo], anchors: List[str]) -> List[TokenInfo]:
    lookup = [normalize_upper_ascii(a) for a in anchors]
    return [i for i in infos if any(a in i.upper for a in lookup)]


def _nearest_value(
    infos: List[TokenInfo],
    anchors: List[TokenInfo],
    predicate,
    max_dy: float = 130.0,
) -> Optional[str]:
    best = None
    for anchor in anchors:
        for tok in infos:
            if tok is anchor:
                continue
            if not predicate(tok):
                continue
            dy = abs(tok.y - anchor.y)
            if dy > max_dy:
                continue
            dx = tok.x - anchor.x
            score = dy + (0 if dx >= -20 else 120) + abs(dx) * 0.03
            if best is None or score < best[0]:
                best = (score, tok.text)
    return best[1] if best else None


def _value_below_anchor(
    infos: List[TokenInfo],
    anchors: List[TokenInfo],
    predicate,
    max_dy: float = 90.0,
    max_dx: float = 380.0,
) -> Optional[str]:
    best = None
    for anchor in anchors:
        for tok in infos:
            if tok is anchor:
                continue
            if tok.y < anchor.y:
                continue
            dy = tok.y - anchor.y
            if dy > max_dy:
                continue
            dx = abs(tok.x - anchor.x)
            if dx > max_dx:
                continue
            if not predicate(tok):
                continue
            score = dy + dx * 0.02
            if best is None or score < best[0]:
                best = (score, tok.text)
    return best[1] if best else None


def _mrz_line_candidates(tokens: List[OCRToken]) -> List[str]:
    # Include raw token texts and grouped lines; prioritize MRZ-like strings.
    raw = [normalize_mrz_line(t.text) for t in tokens if t.text]
    grouped = [normalize_mrz_line(line) for line in _group_tokens_into_lines(tokens) if line]
    candidates = [x for x in (grouped + raw) if x]
    expanded: List[str] = []
    for c in candidates:
        expanded.extend(_expand_mrz_candidate(c))
    candidates = expanded or candidates
    # Keep lines that are likely MRZ: long and containing filler markers.
    ranked = sorted(
        candidates,
        key=lambda s: (
            1 if ("<" in s and len(s) >= 25) else 0,
            len(s),
        ),
        reverse=True,
    )
    # De-duplicate while preserving order.
    out: List[str] = []
    seen = set()
    for item in ranked:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _mrz_pair_score(line1: str, line2: str) -> int:
    l1 = line1[:44].ljust(44, "<")
    l2 = line2[:44].ljust(44, "<")
    score = 0
    if l1.startswith("P<"):
        score += 12
    if re.fullmatch(r"[A-Z<]{3}", l1[2:5]):
        score += 5
    if "<<" in l1:
        score += 4

    if re.fullmatch(r"[A-Z0-9<]{9}", l2[0:9]):
        score += 3
    if l2[9].isdigit():
        score += 4 if compute_mrz_check_digit(l2[0:9]) == l2[9] else -4
    if re.fullmatch(r"[A-Z<]{3}", l2[10:13]):
        score += 2
    if re.fullmatch(r"\d{6}", l2[13:19]):
        score += 2
    if l2[19].isdigit():
        score += 4 if compute_mrz_check_digit(l2[13:19]) == l2[19] else -4
    if re.fullmatch(r"[MF<]", l2[20]):
        score += 2
    if re.fullmatch(r"\d{6}", l2[21:27]):
        score += 2
    if l2[27].isdigit():
        score += 4 if compute_mrz_check_digit(l2[21:27]) == l2[27] else -4
    if l2[43].isdigit():
        comp = compute_mrz_check_digit(l2[0:10] + l2[13:20] + l2[21:43])
        score += 6 if comp == l2[43] else -6
    return score


def _select_best_td3_pair(lines: List[str]) -> Tuple[Optional[str], Optional[str], int]:
    if len(lines) < 2:
        return None, None, -999

    # Prefer likely line1/line2 pools, then fallback to all combinations.
    l1_pool = [x for x in lines if x.startswith("P<")] or lines
    l2_pool = [x for x in lines if not x.startswith("P<")] or lines

    best: Tuple[Optional[str], Optional[str], int] = (None, None, -999)
    for l1 in l1_pool:
        for l2 in l2_pool:
            if l1 == l2:
                continue
            sc = _mrz_pair_score(l1, l2)
            if sc > best[2]:
                best = (l1, l2, sc)

    # Global fallback if pools were too restrictive.
    if best[0] is None or best[1] is None:
        for a, b in combinations(lines, 2):
            for l1, l2 in ((a, b), (b, a)):
                sc = _mrz_pair_score(l1, l2)
                if sc > best[2]:
                    best = (l1, l2, sc)
    return best


def extract_passport(
    full_image_tokens: List[OCRToken],
    mrz_tokens: List[OCRToken],
    non_mrz_lines: List[str],
) -> ExtractionResult:
    result = ExtractionResult()
    infos = _token_infos(full_image_tokens)
    mid_x = (max((t.x for t in infos), default=1000.0)) / 2.0

    mrz_lines = _mrz_line_candidates(mrz_tokens)
    # Fallback: if crop failed, try MRZ-like lines from full image tokens.
    if len(mrz_lines) < 2:
        mrz_lines = _mrz_line_candidates(full_image_tokens)

    line1, line2, pair_score = _select_best_td3_pair(mrz_lines)
    if line1:
        line1 = line1[:44]
    if line2:
        line2 = line2[:44]

    base_conf = avg_ocr_confidence(mrz_tokens)

    if line1 and line2:
        parsed, mrz_warnings = parse_td3_mrz(line1, line2)
        result.warnings.extend(mrz_warnings)
        for key, value in parsed.items():
            field_conf = base_conf
            valid = True
            warning = None

            if key == "passport_no":
                v = validate_doc_number(value, "passport_no")
                value, valid, warning = v.normalized_value or value, v.valid, v.warning
            elif key == "date_of_birth" and value:
                v = validate_date_of_birth(value)
                value, valid, warning = v.normalized_value or value, v.valid, v.warning
            elif key == "date_of_expiry" and value:
                v = validate_date_of_expiry(value)
                value, valid, warning = v.normalized_value or value, v.valid, v.warning
            elif key == "sex":
                v = normalize_sex(value)
                value, valid, warning = v.normalized_value or value, v.valid, v.warning

            field_conf = apply_validation_penalty(field_conf, valid)
            if warning:
                result.warnings.append(warning)
            result.fields[key] = FieldValue(value=value, confidence=round(field_conf, 4))
    else:
        result.warnings.append("mrz_not_found")

    # OCR rules for visual zone fields and MRZ correction overrides.
    def set_if_found(field: str, value: Optional[str], conf: float) -> None:
        if value and value.strip():
            result.fields[field] = FieldValue(value=value.strip(), confidence=round(conf, 4))

    extra_conf = apply_heuristic_penalty(avg_ocr_confidence(full_image_tokens), "medium")
    strong_conf = apply_heuristic_penalty(avg_ocr_confidence(full_image_tokens), "strong")

    a_type = _find_anchors(infos, ["TIPI/TYPE", "TYPE"])
    a_code = _find_anchors(infos, ["KODI/CODE", "CODE"])
    a_pass_no = _find_anchors(infos, ["PASSPORT NO", "NR. PASAPORTES/PASSPORT NO"])
    a_surname = _find_anchors(infos, ["MBIEMRI/SURNAME", "SURNAME"])
    a_name = _find_anchors(infos, ["EMRI/GIVEN NAME", "GIVEN NAME"])
    a_nat = _find_anchors(infos, ["SHTETESIA/NATIONALITY", "NATIONALITY"])
    a_dob = _find_anchors(infos, ["DATELINDJA/DATE OF BIRTH", "DATE OF BIRTH"])
    a_sex = _find_anchors(infos, ["GJINIA/SEX", "SEX"])
    a_pob = _find_anchors(infos, ["VENDLINDJA/PLACE OF BIRTH", "PLACE OF BIRTH"])
    a_issue = _find_anchors(infos, ["DATA E LESHIMIT/DATE OF ISSUE", "DATE OF ISSUE"])
    a_expiry = _find_anchors(infos, ["DATA E SKADIMIT/DATE OF EXPIRY", "DATE OF EXPIRY"])
    a_authority = _find_anchors(infos, ["AUTORITETI LESHUES/AUTHORITY", "AUTHORITY"])
    a_personal = _find_anchors(infos, ["NR. PERSONAL/PERSONAL NO", "PERSONAL NO"])

    visual_type = _nearest_value(infos, a_type, lambda t: re.fullmatch(r"[A-Z]", t.upper))
    visual_code = _nearest_value(infos, a_code, lambda t: re.fullmatch(r"[A-Z]{3}", t.upper))
    visual_passport_no = _nearest_value(infos, a_pass_no, lambda t: re.fullmatch(r"[A-Z]{1,2}\d{6,8}", t.upper))
    visual_surname = _value_below_anchor(infos, a_surname, lambda t: re.fullmatch(r"[A-Z][A-Z -]{2,30}", t.upper))
    visual_name = _value_below_anchor(infos, a_name, lambda t: re.fullmatch(r"[A-Z][A-Z -]{1,30}", t.upper))
    visual_nationality = _nearest_value(infos, a_nat, lambda t: "/" in t.text or re.fullmatch(r"[A-Z]{3}", t.upper))
    visual_dob = _nearest_value(infos, a_dob, lambda t: re.search(r"\d{2}[./-]\d{2}[./-]\d{4}", t.text))
    visual_sex = _nearest_value(infos, a_sex, lambda t: t.upper in {"M", "F"})
    visual_place_of_birth = _nearest_value(
        infos,
        a_pob,
        lambda t: (
            "," in t.text
            or re.fullmatch(r"[A-Z][A-Z ]{3,40}", t.upper)
            or re.fullmatch(r"[A-Z][A-Z ]{3,40},\s*[A-Z]{3}", t.upper)
        ),
    )
    visual_issue = _value_below_anchor(
        infos,
        a_issue,
        lambda t: re.search(r"\d{2}[./-]\d{2}[./-]\d{4}", t.text) and t.x < mid_x,
        max_dy=120.0,
        max_dx=500.0,
    )
    visual_expiry = _value_below_anchor(
        infos,
        a_expiry,
        lambda t: re.search(r"\d{2}[./-]\d{2}[./-]\d{4}", t.text) and t.x >= mid_x,
        max_dy=120.0,
        max_dx=500.0,
    )
    visual_authority = _nearest_value(infos, a_authority, lambda t: re.fullmatch(r"[A-Z]{2,12}", t.upper))
    visual_personal_no = _nearest_value(infos, a_personal, lambda t: re.fullmatch(r"[A-Z]\d{8}[A-Z]", t.upper))

    # line-based fallback when positional matching fails
    visual_place_of_birth = visual_place_of_birth or safe_find_after_anchor(non_mrz_lines, ["PLACE OF BIRTH", "VENDLINDJA/PLACE OF BIRTH"])
    visual_authority = visual_authority or safe_find_after_anchor(non_mrz_lines, ["AUTHORITY", "AUTORITETI LESHUES/AUTHORITY"])
    visual_type = visual_type or safe_find_after_anchor(non_mrz_lines, ["TIPI/TYPE", "TYPE"])
    visual_code = visual_code or safe_find_after_anchor(non_mrz_lines, ["KODI/CODE", "CODE"])
    visual_passport_no = visual_passport_no or safe_find_after_anchor(non_mrz_lines, ["PASSPORT NO", "NR. PASAPORTES/PASSPORT NO"])
    visual_surname = visual_surname or safe_find_after_anchor(non_mrz_lines, ["MBIEMRI/SURNAME", "SURNAME"])
    visual_name = visual_name or safe_find_after_anchor(non_mrz_lines, ["EMRI/GIVEN NAME", "GIVEN NAME"])
    visual_nationality = visual_nationality or safe_find_after_anchor(non_mrz_lines, ["SHTETESIA/NATIONALITY", "NATIONALITY"])
    visual_dob = visual_dob or safe_find_after_anchor(non_mrz_lines, ["DATELINDJA/DATE OF BIRTH", "DATE OF BIRTH"])
    visual_sex = visual_sex or safe_find_after_anchor(non_mrz_lines, ["GJINIA/SEX", "SEX"])
    visual_personal_no = visual_personal_no or safe_find_after_anchor(non_mrz_lines, ["NR. PERSONAL/PERSONAL NO", "PERSONAL NO"])

    set_if_found("place_of_birth", visual_place_of_birth, extra_conf)
    set_if_found("authority", visual_authority, extra_conf)

    issue_candidate = visual_issue or safe_find_after_anchor(non_mrz_lines, ["DATE OF ISSUE", "ISSUE DATE"])
    if issue_candidate:
        issue_match = re.search(r"\d{2}[./-]\d{2}[./-]\d{4}|\d{4}-\d{2}-\d{2}", issue_candidate)
        if issue_match:
            issue = issue_match.group(0)
            valid_issue = validate_date_of_issue(issue)
            conf = apply_validation_penalty(extra_conf, valid_issue.valid)
            set_if_found("date_of_issue", valid_issue.normalized_value or issue, conf)
            if valid_issue.warning:
                result.warnings.append(valid_issue.warning)

    # fallback personal number pattern from visual zone if MRZ absent/empty
    if not result.fields.get("personal_no", FieldValue()).value:
        pno = visual_personal_no or regex_find(non_mrz_lines, r"[A-Z]\d{8}[A-Z]")
        if pno:
            v = validate_doc_number(pno, "personal_no")
            conf = apply_validation_penalty(extra_conf, v.valid)
            set_if_found("personal_no", v.normalized_value or pno, conf)
            if v.warning:
                result.warnings.append(v.warning)

    # Correct suspicious MRZ fields with strong visual anchors when available.
    def current(field: str) -> str:
        return (result.fields.get(field) or FieldValue()).value or ""

    def override_field(field: str, value: Optional[str], conf: float) -> None:
        if value and value.strip():
            result.fields[field] = FieldValue(value=value.strip(), confidence=round(conf, 4))

    if visual_type and (not current("type") or current("type") not in {"P", "I", "A", "D"}):
        candidate = normalize_upper_ascii(visual_type)[:1]
        if candidate:
            override_field("type", candidate, strong_conf)

    if visual_code:
        c = normalize_upper_ascii(visual_code)
        if re.fullmatch(r"[A-Z]{3}", c) and (not current("code") or current("code") != c):
            override_field("code", c, strong_conf)

    if visual_passport_no:
        m = re.search(r"[A-Z]{1,2}\d{6,8}", normalize_upper_ascii(visual_passport_no))
        if m:
            cand = m.group(0)
            v = validate_doc_number(cand, "passport_no")
            if v.valid and (not current("passport_no") or "<" in current("passport_no") or len(current("passport_no")) < 8):
                override_field("passport_no", v.normalized_value or cand, strong_conf)

    # Prefer visual-zone identity text for surname/name when present.
    if visual_surname:
        clean_surname = normalize_upper_ascii(visual_surname).replace("/", " ")
        clean_surname = re.sub(r"[^A-Z\\s-]", "", clean_surname).strip()
        if clean_surname:
            override_field("surname", clean_surname, strong_conf)
    if visual_name:
        clean_name = normalize_upper_ascii(visual_name).replace("/", " ")
        clean_name = re.sub(r"[^A-Z\\s-]", "", clean_name).strip()
        if clean_name:
            override_field("name", clean_name, strong_conf)

    if visual_nationality:
        nat = normalize_upper_ascii(visual_nationality)
        if "/" in nat:
            parts = [p.strip() for p in nat.split("/") if p.strip()]
            # Prefer English visual value when available.
            nat = parts[-1] if parts else nat
        if not re.fullmatch(r"[A-Z]{3}", nat):
            m_nat = re.search(r"\b[A-Z]{3}\b", nat)
            if m_nat and "ALBANIAN" not in nat:
                nat = m_nat.group(0)
        if (re.fullmatch(r"[A-Z]{3}", nat) or nat == "ALBANIAN") and (not current("nationality") or current("nationality") != nat):
            override_field("nationality", nat, strong_conf)

    if visual_dob:
        m = re.search(r"\d{2}[./-]\d{2}[./-]\d{4}", visual_dob)
        if m:
            v = validate_date_of_birth(m.group(0))
            if v.valid and (not current("date_of_birth")):
                override_field("date_of_birth", v.normalized_value or m.group(0), strong_conf)

    if visual_sex:
        v = normalize_sex(visual_sex)
        if v.valid and (not current("sex") or current("sex") not in {"M", "F"}):
            override_field("sex", v.normalized_value or visual_sex, strong_conf)
            result.warnings = [w for w in result.warnings if w != "invalid_sex"]

    if current("date_of_expiry"):
        exp_valid = validate_date_of_expiry(current("date_of_expiry"))
        if not exp_valid.valid:
            expiry_candidate = visual_expiry or safe_find_after_anchor(non_mrz_lines, ["DATE OF EXPIRY", "SKADIMIT/DATE OF EXPIRY"])
            if expiry_candidate:
                m = re.search(r"\d{2}[./-]\d{2}[./-]\d{4}", expiry_candidate)
                if m:
                    v = validate_date_of_expiry(m.group(0))
                    if v.valid:
                        override_field("date_of_expiry", v.normalized_value or m.group(0), strong_conf)
                        result.warnings = [w for w in result.warnings if w != "invalid_date_of_expiry_not_future"]

    canonical_line1 = None
    if current("code") and current("surname") and current("name"):
        s_mrz = re.sub(r"[^A-Z]", "<", normalize_upper_ascii(current("surname")))
        n_mrz = re.sub(r"[^A-Z]", "<", normalize_upper_ascii(current("name")))
        canonical_line1 = f"P<{normalize_upper_ascii(current('code'))}{s_mrz}<<{n_mrz}".ljust(44, "<")[:44]

    result.debug["mrz_selected_line1"] = canonical_line1 or line1
    result.debug["mrz_selected_line2"] = line2
    result.debug["mrz_pair_score"] = pair_score
    result.debug["visual_overrides"] = {
        "type": visual_type,
        "code": visual_code,
        "passport_no": visual_passport_no,
        "surname": visual_surname,
        "name": visual_name,
        "place_of_birth": visual_place_of_birth,
        "authority": visual_authority,
        "date_of_issue": visual_issue,
        "date_of_expiry": visual_expiry,
    }
    return result
