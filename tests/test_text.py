"""Normalization (offsets depend on it keeping the length) and chunking."""

import pytest

from anonymizer.text import chunk_text, normalize


def test_normalize_lowercases_and_strips_accents():
    assert normalize("Rocío Jiménez Ordóñez") == "rocio jimenez ordonez"
    assert normalize("ROCIO") == normalize("Rocío") == "rocio"


@pytest.mark.parametrize("text", [
    "Rocío Jiménez Ordóñez", "ÑANDÚ", "Valérie Dorlac SAS", "Maison V. Dorlac – Comptabilité",
    "emoji ☕ y 👍", "Fábrica textil, Tetuán",
])
def test_normalize_keeps_the_length(text):
    assert len(normalize(text)) == len(text)


class WordTokenizer:
    """Stand-in tokenizer: one token per whitespace-separated word."""

    def __call__(self, line, add_special_tokens=False):
        return {"input_ids": line.split()}


TEXT = "uno dos tres\ncuatro cinco\nseis siete ocho nueve\ndiez\n"


def test_chunks_rebuild_the_original_text():
    chunks = chunk_text(TEXT, WordTokenizer(), max_tokens=5)
    assert "".join(c for _, c in chunks) == TEXT


def test_chunk_offsets_point_into_the_original_text():
    for offset, chunk in chunk_text(TEXT, WordTokenizer(), max_tokens=5):
        assert TEXT[offset:offset + len(chunk)] == chunk


def test_chunks_respect_the_token_limit_and_keep_lines_whole():
    chunks = chunk_text(TEXT, WordTokenizer(), max_tokens=5)
    assert all(len(c.split()) <= 5 for _, c in chunks)
    assert all(c.endswith("\n") for _, c in chunks)
    assert len(chunks) > 1


def test_a_line_longer_than_the_limit_is_an_error():
    with pytest.raises(ValueError, match="single line"):
        chunk_text("uno dos tres cuatro\n", WordTokenizer(), max_tokens=3)


def test_empty_text_gives_no_chunks():
    assert chunk_text("", WordTokenizer()) == []
