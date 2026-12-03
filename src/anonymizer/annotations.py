"""Reading the hand-labeled documents.

Labels are written inline as {{LABEL:text}}, for example:

    [11/02/2025 08:14] {{PER:Alba}}: buenas. alguien sabe algo d {{PER:rocio}}

`parse` removes the marks and returns the clean text plus the character spans.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import ENTITY_LABELS

MARK = re.compile(r"\{\{(" + "|".join(ENTITY_LABELS) + r"):(.+?)\}\}")


@dataclass
class Document:
    name: str
    text: str
    spans: list = field(default_factory=list)


def parse(marked):
    """Return (clean_text, spans) for text containing {{LABEL:text}} marks."""
    leftovers = MARK.sub("", marked)
    if "{{" in leftovers or "}}" in leftovers:
        raise ValueError("broken or unknown label mark (check braces and label names)")
    pieces, spans, last, length = [], [], 0, 0
    for m in MARK.finditer(marked):
        before, word = marked[last:m.start()], m.group(2)
        start = length + len(before)
        spans.append({"entity_group": m.group(1), "word": word,
                      "start": start, "end": start + len(word)})
        pieces += [before, word]
        length = start + len(word)
        last = m.end()
    pieces.append(marked[last:])
    return "".join(pieces), spans


def load_split(data_dir="data"):
    """Return {"train": [file names], "dev": [...], "test": [...]}."""
    return json.loads((Path(data_dir) / "split.json").read_text(encoding="utf-8"))


def load_set(set_name, data_dir="data"):
    """Load every labeled document of one set as a list of Document."""
    documents = []
    for name in load_split(data_dir)[set_name]:
        path = Path(data_dir) / "annotations" / set_name / name
        try:
            text, spans = parse(path.read_text(encoding="utf-8"))
        except ValueError as err:
            raise ValueError(f"{path}: {err}") from err
        documents.append(Document(name, text, spans))
    return documents
