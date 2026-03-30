from core.extract.idcard_rules import extract_id_card
from core.ocr.paddle import OCRToken


def tok(text: str, y: float):
    return OCRToken(text=text, bbox=[[0.0, y], [100.0, y], [100.0, y + 12], [0.0, y + 12]], confidence=0.95)


def test_id_card_rule_extraction() -> None:
    tokens = [
        tok("SURNAME: HOXHOLLI", 10),
        tok("NAME: ERSI", 30),
        tok("NATIONALITY: ALB", 50),
        tok("PLACE OF BIRTH: TIRANE", 70),
        tok("DATE OF BIRTH: 12.03.1999", 80),
        tok("DATE OF ISSUE: 01.06.2020", 90),
        tok("AUTHORITY: MINISTRY OF INTERIOR", 110),
        tok("AB1234567", 130),
        tok("SEX: M", 150),
        tok("DATE OF EXPIRY: 01.06.2030", 170),
        tok("K12345678A", 190),
    ]

    result = extract_id_card(tokens)
    assert result.fields["surname"].value == "HOXHOLLI"
    assert result.fields["name"].value == "ERSI"
    assert result.fields["date_of_birth"].value == "1999-03-12"
    assert result.fields["sex"].value == "M"
    assert result.fields["personal_no"].value == "K12345678A"
    assert all(not w.startswith("missing_") for w in result.warnings)
