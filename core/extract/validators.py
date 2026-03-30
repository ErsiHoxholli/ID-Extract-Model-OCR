import re
from dataclasses import dataclass
from datetime import date
from typing import Optional, Tuple

from core.extract.utils import parse_date_flexible


@dataclass
class ValidationResult:
    normalized_value: Optional[str]
    valid: bool
    warning: Optional[str]


def normalize_iso_date(value: str) -> Optional[str]:
    parsed = parse_date_flexible(value)
    if not parsed:
        return None
    return parsed.isoformat()


def validate_date_of_birth(value: str) -> ValidationResult:
    norm = normalize_iso_date(value)
    if not norm:
        return ValidationResult(None, False, "invalid_date_of_birth_format")
    if norm >= date.today().isoformat():
        return ValidationResult(norm, False, "invalid_date_of_birth_not_past")
    return ValidationResult(norm, True, None)


def validate_date_of_expiry(value: str) -> ValidationResult:
    norm = normalize_iso_date(value)
    if not norm:
        return ValidationResult(None, False, "invalid_date_of_expiry_format")
    if norm <= date.today().isoformat():
        return ValidationResult(norm, False, "invalid_date_of_expiry_not_future")
    return ValidationResult(norm, True, None)


def validate_date_of_issue(value: str) -> ValidationResult:
    norm = normalize_iso_date(value)
    if not norm:
        return ValidationResult(None, False, "invalid_date_of_issue_format")
    if norm > date.today().isoformat():
        return ValidationResult(norm, False, "invalid_date_of_issue_in_future")
    return ValidationResult(norm, True, None)


def validate_doc_number(value: str, field: str) -> ValidationResult:
    candidate = value.strip().upper()
    if re.fullmatch(r"[A-Z0-9<]{6,20}", candidate):
        return ValidationResult(candidate, True, None)
    return ValidationResult(candidate, False, f"invalid_{field}_format")


def normalize_sex(value: str) -> ValidationResult:
    candidate = value.strip().upper()
    if candidate in {"M", "MALE"}:
        return ValidationResult("M", True, None)
    if candidate in {"F", "FEMALE"}:
        return ValidationResult("F", True, None)
    return ValidationResult(candidate if candidate else None, False, "invalid_sex")
