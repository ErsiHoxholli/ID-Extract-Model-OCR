from core.extract.validators import (
    normalize_sex,
    validate_date_of_birth,
    validate_date_of_expiry,
    validate_doc_number,
)


def test_validate_dob_past() -> None:
    res = validate_date_of_birth("12.03.1999")
    assert res.valid
    assert res.normalized_value == "1999-03-12"


def test_validate_expiry_future() -> None:
    res = validate_date_of_expiry("2030-06-01")
    assert res.valid


def test_validate_doc_number() -> None:
    res = validate_doc_number("AB1234567", "passport_no")
    assert res.valid


def test_normalize_sex() -> None:
    assert normalize_sex("male").normalized_value == "M"
