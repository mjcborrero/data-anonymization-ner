"""Each regex must match its target and must not match look-alikes (the 'traps')."""

import pytest

from anonymizer.detectors import find_regex


def matches(label, text):
    """Texts matched by one pattern only."""
    return [e["word"] for e in find_regex(text) if e["entity_group"] == label]


IBAN = "ES76 0182 5436 1102 0158 7743"


@pytest.mark.parametrize("text", [
    IBAN,                                          # grouped by spaces
    "ES7601825436110201587743",                    # no separators
    "ES76-0182-5436-1102-0158-7743",               # hyphens
])
def test_iban_variants_match(text):
    assert matches("IBAN", text) == [text]


@pytest.mark.parametrize("text", [
    "ES76 0182 5436 1102 0158 774",                # too short
    "XES76 0182 5436 1102 0158 7743",              # part of a longer word
    "FR76 0182 5436 1102 0158 7743",               # not a Spanish IBAN
])
def test_iban_traps_do_not_match(text):
    assert matches("IBAN", text) == []


def test_cif_matches_only_the_real_one():
    sample = "CIF B11487302 | ref XB11487302 | code B1148730 | order B114873021 | lower b11487302"
    assert matches("CIF", sample) == ["B11487302"]


def test_naf_matches_only_the_real_one():
    sample = ("NAF 11/10345678/64 | fecha 11/10/2025 | caso 318/2025/CC/00417 | "
              "corto 11/1034567/64 | largo 11/10345678/645")
    assert matches("NAF", sample) == ["11/10345678/64"]


def test_case_number_matches_only_the_real_ones():
    sample = ("Expediente 318/2025/CC/00417 | otro 318/2025/CC/02964 | fecha 11/10/2025 | "
              "ruta RRHH/Bajas/2025/E037 | corto 318/2025/CC/0041 | largo 1318/2025/CC/00417")
    assert matches("CASE", sample) == ["318/2025/CC/00417", "318/2025/CC/02964"]


def test_employee_code():
    assert matches("EMP", "Empleada: Ana (E037) y E099.") == ["E037", "E099"]
    assert matches("EMP", "E0370 | E37 | XE037 | e037") == []


def test_match_offsets_point_at_the_original_text():
    text = f"IBAN: {IBAN}."
    (hit,) = [e for e in find_regex(text) if e["entity_group"] == "IBAN"]
    assert text[hit["start"]:hit["end"]] == IBAN
