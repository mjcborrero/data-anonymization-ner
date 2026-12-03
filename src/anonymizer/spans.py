"""Operations on entity spans.

A span is a dict with at least `entity_group`, `start` and `end`, where `start`
and `end` are character offsets into the text (`end` is exclusive).
"""

import re


def merge(*sources):
    """Join overlapping spans from any number of sources into single spans.

    The merged span covers all of its parts and keeps the label of the longest
    one. Spans that only touch (end == start) are not joined.
    """
    spans = sorted((e for src in sources for e in src), key=lambda e: e["start"])
    merged = []  # each item: [start, end, longest original span]
    for e in spans:
        if merged and e["start"] < merged[-1][1]:
            group = merged[-1]
            group[1] = max(group[1], e["end"])
            if e["end"] - e["start"] > group[2]["end"] - group[2]["start"]:
                group[2] = e
        else:
            merged.append([e["start"], e["end"], e])
    return [{**best, "start": s, "end": end} for s, end, best in merged]


def expand_to_words(text, spans):
    """Grow any span that cuts through the middle of a word."""
    result = []
    for e in spans:
        start, end = e["start"], e["end"]
        while start > 0 and text[start - 1].isalnum() and text[start].isalnum():
            start -= 1
        while end < len(text) and text[end].isalnum() and text[end - 1].isalnum():
            end += 1
        result.append({**e, "start": start, "end": end})
    return result


def join_neighbors(text, spans):
    """Join same-label spans separated only by spaces, tabs, nothing or one hyphen."""
    result = []
    for e in sorted(spans, key=lambda e: e["start"]):
        if result:
            prev = result[-1]
            gap = text[prev["end"]:e["start"]]
            if e["entity_group"] == prev["entity_group"] and re.fullmatch(r"[ \t]*|-", gap):
                result[-1] = {**prev, "end": e["end"]}
                continue
        result.append(e)
    return result


def repair(text, spans):
    """Fix split names: expand to whole words, merge overlaps, join neighbors."""
    return join_neighbors(text, merge(expand_to_words(text, spans)))


def overlaps(a, b):
    """True if two spans share at least one character."""
    return a["start"] < b["end"] and a["end"] > b["start"]


def covered_chars(text, spans):
    """Set of positions of non-space characters covered by any span."""
    return {i for e in spans for i in range(e["start"], e["end"]) if not text[i].isspace()}
