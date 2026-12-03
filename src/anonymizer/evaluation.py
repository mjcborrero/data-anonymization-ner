"""Scoring a detector against the hand-labeled documents.

`predict_fn` is any callable text -> spans. Predictions with labels other than
those in ENTITY_LABELS are ignored.
"""

import re

from .config import ENTITY_LABELS
from .spans import covered_chars
from .text import normalize

STOP_WORDS = {"de", "del", "la", "las", "los", "el", "sas", "srl", "dr", "dra", "sr", "sra"}


def prf(true_positives, n_predicted, n_gold):
    """Precision, recall and F1, rounded to 3 decimals."""
    precision = true_positives / n_predicted if n_predicted else 0.0
    recall = true_positives / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return round(precision, 3), round(recall, 3), round(f1, 3)


def strict_scores(gold, pred, labels=ENTITY_LABELS):
    """Strict matching: start, end and label must all be exact.

    `gold` and `pred` are sets of (document, start, end, label).
    Returns {label: {...}} including an "ALL" entry.
    """
    correct = gold & pred
    scores = {}
    for label in (*labels, "ALL"):
        def count(items):
            return sum(label in ("ALL", item[3]) for item in items)
        precision, recall, f1 = prf(count(correct), count(pred), count(gold))
        scores[label] = {"precision": precision, "recall": recall, "f1": f1,
                         "gold": count(gold), "predicted": count(pred), "correct": count(correct)}
    return scores


def evaluate(predict_fn, documents, verbose=True):
    """Score `predict_fn` on a list of Document. Returns a dict of results."""
    gold, pred = set(), set()
    total_chars = covered = 0
    for doc in documents:
        found = [e for e in predict_fn(doc.text) if e["entity_group"] in ENTITY_LABELS]
        gold |= {(doc.name, e["start"], e["end"], e["entity_group"]) for e in doc.spans}
        pred |= {(doc.name, e["start"], e["end"], e["entity_group"]) for e in found}
        gold_chars = covered_chars(doc.text, doc.spans)
        total_chars += len(gold_chars)
        covered += len(gold_chars & covered_chars(doc.text, found))
    result = {"strict": strict_scores(gold, pred),
              "char_recall": round(covered / total_chars, 3) if total_chars else 0.0,
              "uncovered_chars": total_chars - covered, "gold_chars": total_chars}
    if verbose:
        for label, s in result["strict"].items():
            print(f"{label:4} precision={s['precision']} recall={s['recall']} f1={s['f1']} "
                  f"(gold={s['gold']}, predicted={s['predicted']}, correct={s['correct']})")
        print(f"character recall: {result['char_recall']} "
              f"({covered}/{total_chars}; {result['uncovered_chars']} characters uncovered)")
    return result


def words(text):
    """Meaningful lowercase words of an entity, for the seen/unseen split."""
    return {w for w in re.findall(r"\w+", normalize(text)) if len(w) > 1 and w not in STOP_WORDS}


def train_vocabulary(train_documents):
    """All meaningful words that appear inside labeled entities of the training set."""
    vocabulary = set()
    for doc in train_documents:
        for e in doc.spans:
            vocabulary |= words(e["word"])
    return vocabulary


def seen_report(predict_fn, documents, vocabulary, verbose=True):
    """Score separately entities that share a word with the training set ("seen") or not.

    "fully hidden" means every non-space character of the entity was covered by
    some predicted span, with any label. That is the number that matters for leaks.
    """
    stats = {g: {"total": 0, "exact": 0, "hidden": 0} for g in ("seen", "unseen")}
    for doc in documents:
        found = [e for e in predict_fn(doc.text) if e["entity_group"] in ENTITY_LABELS]
        exact = {(e["start"], e["end"], e["entity_group"]) for e in found}
        pred_chars = covered_chars(doc.text, found)
        for g in doc.spans:
            group = "seen" if words(g["word"]) & vocabulary else "unseen"
            stats[group]["total"] += 1
            stats[group]["exact"] += (g["start"], g["end"], g["entity_group"]) in exact
            stats[group]["hidden"] += covered_chars(doc.text, [g]) <= pred_chars
    if verbose:
        for group, s in stats.items():
            n = s["total"] or 1
            print(f"{group:7} total={s['total']}  exact={s['exact']} ({s['exact'] / n:.0%})  "
                  f"fully hidden={s['hidden']} ({s['hidden'] / n:.0%})")
    return stats


def list_errors(predict_fn, documents):
    """Print entities with uncovered characters (LEAK) and predictions matching no label (EXTRA)."""
    for doc in documents:
        found = [e for e in predict_fn(doc.text) if e["entity_group"] in ENTITY_LABELS]
        pred_chars = covered_chars(doc.text, found)
        for g in doc.spans:
            missing = [i for i in range(g["start"], g["end"])
                       if not doc.text[i].isspace() and i not in pred_chars]
            if missing:
                print("LEAK  |", doc.name, "|", g["entity_group"], repr(g["word"]),
                      "| uncovered:", repr("".join(doc.text[i] for i in missing)))
        for e in found:
            if not any(e["start"] < g["end"] and e["end"] > g["start"] for g in doc.spans):
                print("EXTRA |", doc.name, "|", e["entity_group"], repr(doc.text[e["start"]:e["end"]]))
