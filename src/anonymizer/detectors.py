"""The three detectors: regular expressions, a company gazetteer and a NER model.

Every detector returns spans with the same shape as the model's output:
{"entity_group", "word", "start", "end"}.
"""

import re

from .config import COMPANIES, ENTITY_LABELS, MODEL_NAME, PATTERNS
from .spans import merge, repair
from .text import chunk_text, normalize


def find_regex(text, patterns=PATTERNS):
    """Find fixed-format identifiers (IBAN, NAF, ...)."""
    return [{"entity_group": label, "word": m.group(), "start": m.start(), "end": m.end()}
            for label, pattern in patterns.items()
            for m in re.finditer(pattern, text)]


def find_companies(text, companies=COMPANIES):
    """Find known companies under any of their aliases, ignoring case and accents."""
    norm = normalize(text)
    if len(norm) != len(text):
        raise ValueError("normalization changed the text length; offsets would be wrong")
    found = []
    for canonical, aliases in companies.items():
        for alias in aliases:
            # (?<!\w) / (?!\w) instead of \b so aliases ending in "." still match.
            for m in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", norm):
                found.append({"entity_group": "COMPANY", "canonical": canonical,
                              "word": text[m.start():m.end()],
                              "start": m.start(), "end": m.end()})
    return found


def load_ner(model=MODEL_NAME, device=None):
    """Load a Hugging Face token-classification pipeline.

    Keep aggregation_strategy="simple": with this model, "first" produces wrong
    character offsets (it attaches punctuation to entities).
    `device` can be "mps" (Apple GPU), "cuda" or None for the CPU.
    """
    from transformers import pipeline

    kwargs = {"device": device} if device else {}
    return pipeline("token-classification", model=model,
                    aggregation_strategy="simple", **kwargs)


class ModelDetector:
    """Run a NER pipeline over documents of any length."""

    def __init__(self, ner_pipeline, labels=ENTITY_LABELS, use_repair=True):
        self.ner = ner_pipeline
        self.labels = set(labels)
        self.use_repair = use_repair

    def __call__(self, text):
        found = []
        for offset, chunk in chunk_text(text, self.ner.tokenizer):
            for e in self.ner(chunk):
                if e["entity_group"] in self.labels:
                    found.append({**e, "start": e["start"] + offset, "end": e["end"] + offset})
        return repair(text, found) if self.use_repair else found


def union(*detectors):
    """Combine several detectors: keep everything any of them finds."""
    def detect(text):
        return repair(text, merge(*(d(text) for d in detectors)))
    return detect
