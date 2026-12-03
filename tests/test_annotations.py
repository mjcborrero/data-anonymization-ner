"""Reading {{LABEL:text}} marks, and guarding the real labeled data."""

from pathlib import Path

import pytest

from anonymizer.annotations import load_set, load_split, parse

DATA = Path(__file__).resolve().parent.parent / "data"


def test_parse_removes_marks_and_returns_character_spans():
    text, spans = parse("[08:14] {{PER:Alba}}: buenas, voy a {{LOC:jerez}}")
    assert text == "[08:14] Alba: buenas, voy a jerez"
    assert [(s["entity_group"], text[s["start"]:s["end"]]) for s in spans] == [
        ("PER", "Alba"), ("LOC", "jerez")]


def test_parse_without_marks_returns_the_text_unchanged():
    assert parse("nada que ver") == ("nada que ver", [])


@pytest.mark.parametrize("bad", [
    "{{PERS:Alba}}",         # unknown label
    "{{PER:Alba}",           # missing brace
    "{{PER:{{ORG:Alba}}}}",  # nested marks
    "Alba}}",                # stray brace
])
def test_parse_rejects_broken_marks(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_split_sizes():
    split = load_split(DATA)
    assert {k: len(v) for k, v in split.items()} == {"train": 16, "dev": 6, "test": 8}


def test_no_file_is_in_two_sets():
    split = load_split(DATA)
    names = [n for v in split.values() for n in v]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("set_name, documents, entities", [
    ("train", 16, 271),
    ("dev", 6, 86),
    ("test", 8, 126),
])
def test_labeled_data_has_not_changed(set_name, documents, entities):
    """Fails if a label file is edited by accident. Update the numbers if labels change on purpose."""
    docs = load_set(set_name, DATA)
    assert len(docs) == documents
    assert sum(len(d.spans) for d in docs) == entities


def test_every_span_points_at_its_own_text():
    for set_name in ("train", "dev", "test"):
        for doc in load_set(set_name, DATA):
            for s in doc.spans:
                assert doc.text[s["start"]:s["end"]] == s["word"], doc.name
