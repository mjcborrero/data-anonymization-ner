"""Text helpers: normalization for matching, and chunking for the model's length limit."""

import unicodedata

from .config import MAX_CHUNK_TOKENS


def normalize(text):
    """Lowercase and strip accents, for matching only.

    The result must have the same length as the input so character offsets
    found in the normalized copy are valid in the original text.
    """
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def chunk_text(text, tokenizer, max_tokens=MAX_CHUNK_TOKENS):
    """Split `text` into whole-line chunks of at most `max_tokens` tokens.

    Returns a list of (offset, chunk) pairs, where `offset` is the position of
    the chunk in `text`. Joining the chunks gives back the original text.
    """
    chunks, start, current, size = [], 0, "", 0
    for line in text.splitlines(keepends=True):
        n_tokens = len(tokenizer(line, add_special_tokens=False)["input_ids"])
        if n_tokens > max_tokens:
            raise ValueError(f"a single line has {n_tokens} tokens (limit {max_tokens})")
        if current and size + n_tokens > max_tokens:
            chunks.append((start, current))
            start += len(current)
            current, size = "", 0
        current += line
        size += n_tokens
    if current:
        chunks.append((start, current))
    return chunks
