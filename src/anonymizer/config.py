"""Project-wide settings: model, labels, regex patterns, gazetteer and redaction policy."""

# Pretrained multilingual NER model that we fine-tune.
MODEL_NAME = "Davlan/xlm-roberta-base-ner-hrl"

# Entity types we label by hand and train on.
ENTITY_LABELS = ("PER", "ORG", "LOC")

# The model reads at most 512 tokens; we chunk long documents below that.
MAX_CHUNK_TOKENS = 400

# Fixed-format identifiers, found with regular expressions (no model needed).
PATTERNS = {
    "IBAN": r"\bES\d{2}(?:[ -]?\d{4}){5}\b",
    "CIF": r"\b[A-Z]\d{8}\b",
    "NAF": r"\b\d{2}[ /]?\d{8}[ /]?\d{2}\b",
    "CASE": r"\b\d{3}/\d{4}/[A-Z]{2}/\d{5}\b",
    "EMP": r"\bE\d{3}\b",
}

# Known companies and their aliases. Aliases are written in normalized form
# (lowercase, no accents); see anonymizer.text.normalize.
COMPANIES = {
    "Dorlac": ["dorlac", "v. dorlac", "valerie dorlac", "valerie dorlac sas"],
    "Kestrel": ["kestrel", "kestrel london"],
    "Vernici": ["vernici", "vernici arcadia", "vernici arcadia s.r.l."],
}

# Labels that are replaced by a placeholder. CIF (a company tax ID) is detected
# but deliberately NOT hidden; add "CIF" here to hide it.
TO_REDACT = frozenset({"PER", "ORG", "LOC", "COMPANY", "IBAN", "NAF", "CASE", "EMP"})

# Header fields copied to the output. `author` is anonymized; `path` is dropped
# because folder and file names contain people's names.
HEADER_KEEP = ("date", "department", "language", "doc_type", "access")
