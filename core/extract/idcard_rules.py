import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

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


@dataclass
class TokenInfo:
    text: str
    upper: str
    x: float
    y: float


def _clean_name(v: Optional[str]) -> Optional[str]:
    if not v:
        return None
    value = re.sub(r"[^A-Za-z\-\s]", "", v).strip()
    return value.upper() if value else None


def _token_infos(tokens: List[OCRToken]) -> List[TokenInfo]:
    infos: List[TokenInfo] = []
    for token in tokens:
        if not token.text or not token.text.strip():
            continue
        xs = [p[0] for p in token.bbox]
        ys = [p[1] for p in token.bbox]
        infos.append(
            TokenInfo(
                text=token.text.strip(),
                upper=normalize_upper_ascii(token.text),
                x=sum(xs) / len(xs),
                y=sum(ys) / len(ys),
            )
        )
    return sorted(infos, key=lambda t: (t.y, t.x))


def _find_anchors(infos: List[TokenInfo], patterns: List[str]) -> List[TokenInfo]:
    p = [normalize_upper_ascii(x) for x in patterns]
    return [info for info in infos if any(x in info.upper for x in p)]


def _nearest_value(
    infos: List[TokenInfo],
    anchors: List[TokenInfo],
    predicate: Callable[[TokenInfo], bool],
    max_dy: float = 120.0,
) -> Optional[str]:
    best: Optional[Tuple[float, str]] = None
    for anchor in anchors:
        for info in infos:
            if info is anchor:
                continue
            if not predicate(info):
                continue
            dy = abs(info.y - anchor.y)
            if dy > max_dy:
                continue
            dx = info.x - anchor.x
            # Prefer right-side same-row values, then near below.
            score = dy + (0 if dx >= -30 else 140) + abs(dx) * 0.03
            if best is None or score < best[0]:
                best = (score, info.text)
    return best[1] if best else None


def _near_values(
    infos: List[TokenInfo],
    anchors: List[TokenInfo],
    predicate: Callable[[TokenInfo], bool],
    max_dy: float = 120.0,
) -> List[TokenInfo]:
    out: List[Tuple[float, TokenInfo]] = []
    for anchor in anchors:
        for info in infos:
            if info is anchor:
                continue
            if not predicate(info):
                continue
            dy = abs(info.y - anchor.y)
            if dy > max_dy:
                continue
            dx = info.x - anchor.x
            score = dy + (0 if dx >= -30 else 140) + abs(dx) * 0.03
            out.append((score, info))
    out.sort(key=lambda x: x[0])
    seen = set()
    ordered: List[TokenInfo] = []
    for _, info in out:
        if info.text not in seen:
            ordered.append(info)
            seen.add(info.text)
    return ordered


def _date_text(s: str) -> Optional[str]:
    m = re.search(r"\d{2}[./-]\d{2}[./-]\d{4}", s)
    return m.group(0) if m else None


def extract_id_card(tokens: List[OCRToken]) -> ExtractionResult:
    result = ExtractionResult()
    infos = _token_infos(tokens)
    lines = [info.text for info in infos]
    line_upper = [normalize_upper_ascii(line) for line in lines]
    base_conf = avg_ocr_confidence(tokens)

    def put_field(field: str, value: Optional[str], valid: bool = True, warning: Optional[str] = None, strength: str = "medium") -> None:
        if not value:
            return
        conf = apply_heuristic_penalty(base_conf, strength)
        conf = apply_validation_penalty(conf, valid)
        result.fields[field] = FieldValue(value=value, confidence=round(conf, 4))
        if warning:
            result.warnings.append(warning)

    surname_anchor = _find_anchors(infos, ["SURNAME", "MBIEMRI"])
    name_anchor = _find_anchors(infos, ["GIVEN NAME", "EMRI/ GIVEN", "NAME"])
    nationality_anchor = _find_anchors(infos, ["NATIONALITY", "SHTETESIA"])
    pob_anchor = _find_anchors(infos, ["PLACE OF BIRTH", "VENDLINDJA"])
    dob_anchor = _find_anchors(infos, ["DATE OF BIRTH", "DATELINDJA", "BIRTH"])
    issue_anchor = _find_anchors(infos, ["DATE OF ISSUE", "LESHIMIT", "OF ISSUE"])
    expiry_anchor = _find_anchors(infos, ["DATE OF EXPIRY", "SKADIMIT", "EXPIRY"])
    authority_anchor = _find_anchors(infos, ["AUTHORITY", "AUTORITET"])
    card_anchor = _find_anchors(infos, ["CARD NO", "LETERNJOFTIM/CARD"])
    pno_anchor = _find_anchors(infos, ["PERSONAL NO", "NR. PERSONAL"])
    sex_anchor = _find_anchors(infos, ["SEX", "GJINIA"])

    surname = _clean_name(safe_find_after_anchor(lines, ["SURNAME", "MBIEMER"]))
    name = _clean_name(safe_find_after_anchor(lines, ["NAME", "EMER"]))
    if not surname:
        surname = _clean_name(_nearest_value(infos, surname_anchor, lambda t: bool(re.fullmatch(r"[A-Z][A-Z\- ]{2,30}", t.upper))))
    if not name:
        name = _clean_name(_nearest_value(infos, name_anchor, lambda t: bool(re.fullmatch(r"[A-Z][A-Z\- ]{2,30}", t.upper))))

    nationality = _nearest_value(
        infos,
        nationality_anchor,
        lambda t: ("/" in t.text or bool(re.fullmatch(r"[A-Z][A-Z ]{2,30}", t.upper)))
        and "CARD" not in t.upper
        and "NO" not in t.upper,
    )
    if not nationality:
        nationality = safe_find_after_anchor(lines, ["NATIONALITY", "SHTETESIA"])
    place_of_birth = _nearest_value(infos, pob_anchor, lambda t: bool(re.fullmatch(r"[A-Z][A-Z ]{2,30}", t.upper)))
    pob_near = _near_values(infos, pob_anchor, lambda t: bool(re.fullmatch(r"[A-Z][A-Z ]{2,30}", t.upper)))
    if pob_near:
        pob_stopwords = {
            "PLACE",
            "BIRTH",
            "OF",
            "VENDLINDJA",
            "VENDLINDJE",
            "DATELINDJA",
            "DATE",
        }
        city = next(
            (
                t.text
                for t in pob_near
                if len(normalize_upper_ascii(t.text).replace(" ", "")) >= 4
                and normalize_upper_ascii(t.text) not in {"ALB", "ALBANIA", "ALBANIAN"}
                and normalize_upper_ascii(t.text) not in pob_stopwords
            ),
            None,
        )
        country_code = next(
            (
                normalize_upper_ascii(t.text)
                for t in pob_near
                if re.fullmatch(r"[A-Z]{3}", normalize_upper_ascii(t.text))
            ),
            None,
        )
        if city and country_code:
            place_of_birth = f"{city}, {country_code}"
        elif city:
            place_of_birth = city
    if not place_of_birth:
        place_of_birth = safe_find_after_anchor(lines, ["PLACE OF BIRTH", "VENDLINDJA"])
    authority = _nearest_value(
        infos,
        authority_anchor,
        lambda t: bool(re.fullmatch(r"[A-Z][A-Z ]{2,40}", t.upper)) and "PERSONAL" not in t.upper,
    )
    if not authority:
        authority = safe_find_after_anchor(lines, ["AUTHORITY", "AUTORITET"])

    put_field("surname", surname, strength="strong")
    put_field("name", name, strength="strong")
    put_field("nationality", normalize_upper_ascii(nationality) if nationality else None)
    put_field("place_of_birth", normalize_upper_ascii(place_of_birth) if place_of_birth else None)
    put_field("authority", normalize_upper_ascii(authority) if authority else None)

    dob_raw = _nearest_value(infos, dob_anchor, lambda t: _date_text(t.text) is not None)
    date_of_birth = _date_text(dob_raw) if dob_raw else None
    if date_of_birth:
        v = validate_date_of_birth(date_of_birth)
        put_field("date_of_birth", v.normalized_value or date_of_birth, v.valid, v.warning)

    issue_raw = _nearest_value(infos, issue_anchor, lambda t: _date_text(t.text) is not None)
    issue = _date_text(issue_raw) if issue_raw else safe_find_after_anchor(lines, ["DATE OF ISSUE", "LESHUAR ME", "ISSUE"]) or regex_find(lines, r"\d{2}[./-]\d{2}[./-]\d{4}")
    if issue:
        v = validate_date_of_issue(issue)
        put_field("date_of_issue", v.normalized_value or issue, v.valid, v.warning)

    expiry_raw = _nearest_value(infos, expiry_anchor, lambda t: _date_text(t.text) is not None)
    expiry = _date_text(expiry_raw) if expiry_raw else safe_find_after_anchor(lines, ["DATE OF EXPIRY", "SKADON", "EXPIRY"]) or regex_find(lines, r"\d{2}[./-]\d{2}[./-]\d{4}")
    if expiry:
        v = validate_date_of_expiry(expiry)
        put_field("date_of_expiry", v.normalized_value or expiry, v.valid, v.warning)

    # Card/personal numbers.
    card_no = _nearest_value(infos, card_anchor, lambda t: bool(re.fullmatch(r"\d{8,10}|[A-Z]{1,2}\d{7,9}", t.upper)))
    if not card_no:
        card_no = regex_find(line_upper, r"\b\d{8,10}\b") or regex_find(line_upper, r"[A-Z]{1,2}\d{7,9}")
    if card_no:
        v = validate_doc_number(card_no, "card_no")
        put_field("card_no", v.normalized_value or card_no, v.valid, v.warning, "strong")

    personal_no = _nearest_value(infos, pno_anchor, lambda t: bool(re.fullmatch(r"[A-Z]\d{8}[A-Z]", t.upper)))
    if not personal_no:
        personal_no = regex_find(line_upper, r"[A-Z]\d{8}[A-Z]") or regex_find(line_upper, r"\d{10}")
    if personal_no:
        v = validate_doc_number(personal_no, "personal_no")
        put_field("personal_no", v.normalized_value or personal_no, v.valid, v.warning, "strong")

    sex_raw = _nearest_value(infos, sex_anchor, lambda t: t.upper in {"M", "F", "MALE", "FEMALE"})
    if not sex_raw:
        sex_raw = safe_find_after_anchor(lines, ["SEX", "GJINIA"]) or regex_find(line_upper, r"\b[MF]\b")
    if sex_raw:
        v = normalize_sex(sex_raw)
        put_field("sex", v.normalized_value or sex_raw, v.valid, v.warning)

    required = {
        "surname",
        "name",
        "nationality",
        "place_of_birth",
        "date_of_issue",
        "authority",
        "card_no",
        "sex",
        "date_of_expiry",
        "personal_no",
    }
    missing = sorted(required - set(result.fields.keys()))
    for field in missing:
        result.warnings.append(f"missing_{field}")

    return result
