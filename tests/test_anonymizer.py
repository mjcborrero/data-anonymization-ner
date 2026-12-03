"""The Anonymizer, tested without a real model (a tiny fake detector stands in)."""

import pytest

from anonymizer.pipeline import Anonymizer, residual_check, split_document

IBAN = "ES76 0182 5436 1102 0158 7743"


def fake_model(names, label="PER"):
    """A detector that 'finds' fixed names, like a model would."""
    def detect(text):
        found = []
        for name in names:
            start = text.find(name)
            while start >= 0:
                found.append({"entity_group": label, "word": name,
                              "start": start, "end": start + len(name)})
                start = text.find(name, start + 1)
        return found
    return detect


def test_regex_entities_are_replaced_and_the_cif_is_left_alone():
    out, mapping = Anonymizer().anonymize(f"IBAN {IBAN}, CIF B11487302, empleada E037")
    assert out == "IBAN [IBAN], CIF B11487302, empleada [EMP]"
    assert mapping == {"IBAN": [IBAN], "EMP": ["E037"]}


def test_cif_is_hidden_when_the_policy_says_so():
    anonymizer = Anonymizer(to_redact={"CIF"})
    assert anonymizer.anonymize("CIF B11487302")[0] == "CIF [CIF]"


def test_company_aliases_become_one_label_whatever_the_case():
    out, _ = Anonymizer().anonymize("Valérie Dorlac SAS escribió a DORLAC y a V. Dorlac.")
    assert out == "[COMPANY] escribió a [COMPANY] y a [COMPANY]."


def test_a_model_span_touching_a_company_is_labeled_company():
    text = "Factura de Maison Valérie Dorlac SAS"
    model = fake_model(["Maison Valérie Dorlac SAS"], label="ORG")
    assert Anonymizer(model=model).anonymize(text)[0] == "Factura de [COMPANY]"


def test_model_entities_get_their_plain_label():
    text = "Alba habló con Hugo en Jerez."
    model = lambda t: (fake_model(["Alba", "Hugo"])(t) + fake_model(["Jerez"], "LOC")(t))
    out, mapping = Anonymizer(model=model).anonymize(text)
    assert out == "[PER] habló con [PER] en [LOC]."
    assert mapping == {"PER": ["Alba", "Hugo"], "LOC": ["Jerez"]}


def test_overlapping_detections_are_replaced_once():
    text = "Contacto: Rocío Jiménez Ordóñez"
    model = lambda t: (fake_model(["Rocío Jiménez"])(t) + fake_model(["Jiménez Ordóñez"])(t))
    assert Anonymizer(model=model).anonymize(text)[0] == "Contacto: [PER]"


def test_company_search_refuses_text_whose_normalization_changes_length():
    """A Korean syllable splits into 3 letters, so offsets in the copy would be wrong."""
    with pytest.raises(ValueError, match="length"):
        Anonymizer().anonymize("한 Dorlac")


def test_text_without_entities_is_unchanged():
    text = "Nada sensible aquí. Total 114.000,00 €."
    assert Anonymizer().anonymize(text) == (text, {})


# --- whole documents -----------------------------------------------------------

RAW = """---
path: RRHH/Bajas/E037_Jimenez_Ordonez/ficha.md
date: 2025-09-30
author: Alba Garrido
department: Recursos Humanos
language: ES
doc_type: HR case file
access: rrhh
---

Empleada: Rocío (E037). IBAN {iban}.
""".format(iban=IBAN)


def test_split_document_reads_header_and_body():
    meta, body = split_document(RAW)
    assert meta["date"] == "2025-09-30" and meta["author"] == "Alba Garrido"
    assert body.strip().startswith("Empleada:")


def test_split_document_without_header():
    assert split_document("solo texto") == ({}, "solo texto")


def test_document_header_is_filtered_and_author_is_hidden():
    model = fake_model(["Alba Garrido", "Rocío"])
    out, _ = Anonymizer(model=model).anonymize_document(RAW)
    assert "path:" not in out and "Jimenez" not in out
    assert "author: [PER]" in out
    assert "date: 2025-09-30" in out and "access: rrhh" in out
    assert "Empleada: [PER] ([EMP]). IBAN [IBAN]." in out
    assert "Garrido" not in out and IBAN not in out


def test_document_mapping_includes_the_author():
    model = fake_model(["Alba Garrido", "Rocío"])
    _, mapping = Anonymizer(model=model).anonymize_document(RAW)
    assert set(mapping["PER"]) == {"Alba Garrido", "Rocío"}


# --- residual check -------------------------------------------------------------

def test_residual_check_flags_a_copy_that_was_missed():
    output = "Hola [PER]. Más tarde, ROCIO volvió."
    assert residual_check(output, {"PER": ["Rocío"]}) == [("PER", "Rocío", 1)]


def test_residual_check_is_quiet_when_everything_was_replaced():
    assert residual_check("Hola [PER].", {"PER": ["Rocío"]}) == []


def test_residual_check_ignores_very_short_texts():
    assert residual_check("ana dijo", {"PER": ["ana"]}, min_len=4) == []


# --- corpus run -------------------------------------------------------------------

def test_anonymize_corpus_writes_neutral_names_and_keeps_the_originals(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "Nomina_Rocio_Jimenez.md").write_text(RAW, encoding="utf-8")
    index, report = Anonymizer(model=fake_model(["Rocío"])).anonymize_corpus(src, out)

    assert [p.name for p in out.iterdir()] == ["doc_001.md"]
    assert "Rocío" not in (out / "doc_001.md").read_text(encoding="utf-8")
    assert (src / "sub" / "Nomina_Rocio_Jimenez.md").read_text(encoding="utf-8") == RAW
    assert list(index) == ["doc_001.md"]
    assert report[0][0] == "doc_001.md" and report[0][2] == []
    assert not any(p.name.startswith("index") for p in tmp_path.rglob("*"))   # key never written
