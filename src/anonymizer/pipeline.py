"""The anonymization pipeline: detect, replace with placeholders, check, write."""

import re
from pathlib import Path

from .config import COMPANIES, HEADER_KEEP, PATTERNS, TO_REDACT
from .detectors import find_companies, find_regex
from .spans import merge, overlaps
from .text import normalize


def split_document(raw):
    """Split a file with a `---` header into (header fields, body)."""
    if not raw.startswith("---"):
        return {}, raw
    _, header, body = raw.split("---", 2)
    return dict(re.findall(r"^(\w+):\s*(.+)$", header, flags=re.M)), body


def residual_check(output, mapping, min_len=4):
    """Find replaced texts that still appear, in any case or accent, in the output.

    A hit means one copy of a text was hidden and another was not.
    Returns a list of (label, original text, number of occurrences).
    """
    norm_out = normalize(output)
    found = []
    for label, originals in mapping.items():
        for original in originals:
            if len(original) >= min_len:
                n = len(re.findall(rf"(?<!\w){re.escape(normalize(original))}(?!\w)", norm_out))
                if n:
                    found.append((label, original, n))
    return found


class Anonymizer:
    """Replace every detected entity by a placeholder such as [PER] or [IBAN].

    `model` is any callable text -> spans (for example a ModelDetector). It is
    optional: without it only the regexes and the gazetteer are used.
    """

    def __init__(self, model=None, patterns=PATTERNS, companies=COMPANIES,
                 to_redact=TO_REDACT, header_keep=HEADER_KEEP):
        self.model = model
        self.patterns = patterns
        self.companies = companies
        self.to_redact = set(to_redact)
        self.header_keep = tuple(header_keep)

    def detect(self, text):
        sources = [find_regex(text, self.patterns), find_companies(text, self.companies)]
        if self.model is not None:
            sources.append(self.model(text))
        return merge(*sources)

    def anonymize(self, text):
        """Return (anonymized text, {label: [original texts]})."""
        companies = find_companies(text, self.companies)
        mapping, pieces, last = {}, [], 0
        for e in self.detect(text):
            label = e["entity_group"]
            # Any span touching a known company becomes COMPANY, whatever the model said.
            if any(overlaps(c, e) for c in companies):
                label = "COMPANY"
            if label not in self.to_redact:
                continue
            word = text[e["start"]:e["end"]]
            originals = mapping.setdefault(label, [])
            if word not in originals:
                originals.append(word)
            pieces += [text[last:e["start"]], f"[{label}]"]
            last = e["end"]
        pieces.append(text[last:])
        return "".join(pieces), mapping

    def anonymize_document(self, raw):
        """Anonymize a whole file: keep allowed header fields, hide `author`, drop `path`."""
        meta, body = split_document(raw)
        body_out, mapping = self.anonymize(body)
        header = "".join(f"{k}: {meta[k]}\n" for k in self.header_keep if k in meta)
        if "author" in meta:
            author_out, author_map = self.anonymize(f"author: {meta['author']}")
            header += author_out + "\n"
            for label, originals in author_map.items():
                known = mapping.setdefault(label, [])
                known += [o for o in originals if o not in known]
        return f"---\n{header}---\n{body_out}", mapping

    def anonymize_corpus(self, src, out_dir="anonymized", limit=None):
        """Anonymize every .md file under `src` into `out_dir` with neutral file names.

        Returns (index, report). `index` maps each new name to the original path;
        it is the key to identifying documents, so it is NOT written to disk here.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        index, report = {}, []
        for i, path in enumerate(sorted(Path(src).rglob("*.md"))[:limit], 1):
            out, mapping = self.anonymize_document(path.read_text(encoding="utf-8"))
            new_name = f"doc_{i:03d}.md"
            (out_dir / new_name).write_text(out, encoding="utf-8")
            index[new_name] = str(path)
            report.append((new_name, sum(len(v) for v in mapping.values()),
                           residual_check(out, mapping)))
        return index, report
