"""Cleaning up detections: merge, expand_to_words, join_neighbors and repair."""

from anonymizer.spans import covered_chars, expand_to_words, join_neighbors, merge, overlaps, repair


def span(text, fragment, label="PER"):
    start = text.find(fragment)
    assert start >= 0, f"{fragment!r} not in text"
    return {"entity_group": label, "word": fragment, "start": start, "end": start + len(fragment)}


def redact(text, spans):
    for e in sorted(spans, key=lambda e: e["start"], reverse=True):
        text = text[:e["start"]] + f"[{e['entity_group']}]" + text[e["end"]:]
    return text


NAME = "Contacto: Rocío Jiménez Ordóñez hoy"


# --- merge ------------------------------------------------------------------

def test_merge_joins_partial_overlap_without_leaking():
    a = [span(NAME, "Rocío Jiménez")]
    b = [span(NAME, "Jiménez Ordóñez")]
    assert redact(NAME, merge(a, b)) == "Contacto: [PER] hoy"


def test_merge_keeps_the_outer_span_when_one_contains_the_other():
    whole = [span(NAME, "Rocío Jiménez Ordóñez")]
    inner = [span(NAME, "Jiménez")]
    assert redact(NAME, merge(whole, inner)) == "Contacto: [PER] hoy"


def test_merge_keeps_separate_spans_separate():
    spans = merge([span(NAME, "Rocío")], [span(NAME, "Ordóñez")])
    assert len(spans) == 2


def test_merge_does_not_join_spans_that_only_touch():
    text = "abcdef"
    a = {"entity_group": "PER", "start": 0, "end": 3}
    b = {"entity_group": "PER", "start": 3, "end": 6}
    assert len(merge([a, b])) == 2


def test_merge_takes_the_label_of_the_longest_span():
    text = "Maison Valérie Dorlac SAS"
    short = span(text, "Dorlac", "COMPANY")
    long = span(text, "Maison Valérie Dorlac SAS", "ORG")
    (only,) = merge([short], [long])
    assert only["entity_group"] == "ORG"
    assert (only["start"], only["end"]) == (0, len(text))


# --- expand_to_words / join_neighbors / repair ------------------------------

def test_expand_to_words_completes_a_cut_word():
    text = "Puri: buenas"
    pieces = [{"entity_group": "PER", "start": 0, "end": 2},
              {"entity_group": "PER", "start": 2, "end": 4}]
    assert [(e["start"], e["end"]) for e in expand_to_words(text, pieces)] == [(0, 4), (0, 4)]


def test_expand_to_words_does_not_swallow_punctuation():
    text = "Hola Puri, adiós"
    (e,) = expand_to_words(text, [span(text, "Pur")])
    assert text[e["start"]:e["end"]] == "Puri"


def test_repair_fixes_a_name_split_inside_a_word():
    text = "Puri: buenas"
    pieces = [{"entity_group": "PER", "start": 0, "end": 2},
              {"entity_group": "PER", "start": 2, "end": 4}]
    assert redact(text, repair(text, pieces)) == "[PER]: buenas"


def test_repair_joins_first_name_and_surname():
    spans = [span(NAME, "Rocío"), span(NAME, "Jiménez")]
    # Ordóñez was never detected, so nothing can hide it: repair does not invent spans.
    assert redact(NAME, repair(NAME, spans)) == "Contacto: [PER] Ordóñez hoy"


def test_repair_completes_a_partly_detected_surname():
    spans = [span(NAME, "Rocío"), span(NAME, "Jiménez"), span(NAME, "Ordó")]
    assert redact(NAME, repair(NAME, spans)) == "Contacto: [PER] hoy"


def test_repair_keeps_two_people_separated_by_a_comma():
    text = "Presentes: Alba, Hugo"
    spans = [span(text, "Alba"), span(text, "Hugo")]
    assert redact(text, repair(text, spans)) == "Presentes: [PER], [PER]"


def test_join_neighbors_needs_the_same_label():
    text = "Ana Madrid"
    spans = [span(text, "Ana", "PER"), span(text, "Madrid", "LOC")]
    assert len(join_neighbors(text, spans)) == 2


def test_join_neighbors_does_not_cross_a_line_break():
    text = "Julien Robert\nInspector"
    spans = [span(text, "Julien Robert"), span(text, "Inspector")]
    assert len(join_neighbors(text, spans)) == 2


def test_join_neighbors_accepts_a_hyphen():
    text = "Ana-Belén"
    spans = [span(text, "Ana"), span(text, "Belén")]
    (joined,) = join_neighbors(text, spans)
    assert text[joined["start"]:joined["end"]] == "Ana-Belén"


# --- small helpers -----------------------------------------------------------

def test_overlaps():
    a = {"start": 0, "end": 5}
    assert overlaps(a, {"start": 4, "end": 8})
    assert not overlaps(a, {"start": 5, "end": 8})


def test_covered_chars_ignores_spaces():
    text = "ab cd"
    assert covered_chars(text, [{"start": 0, "end": 5}]) == {0, 1, 3, 4}
