from core.extract.passport_mrz import compute_mrz_check_digit, parse_td3_mrz


def test_compute_mrz_check_digit_known_value() -> None:
    assert compute_mrz_check_digit("L898902C3") == "6"


def test_parse_td3_mrz_core_fields() -> None:
    line1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    line2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    parsed, warnings = parse_td3_mrz(line1, line2)

    assert parsed["passport_no"] == "L898902C3"
    assert parsed["surname"] == "ERIKSSON"
    assert parsed["name"] == "ANNA MARIA"
    assert parsed["nationality"] == "UTO"
    assert parsed["sex"] == "F"
    assert parsed["date_of_birth"] == "1974-08-12"
    assert parsed["date_of_expiry"] == "2012-04-15"
    assert warnings == []
