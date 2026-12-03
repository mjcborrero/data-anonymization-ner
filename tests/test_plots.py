"""Smoke tests: the charts build from evaluation-shaped data (skipped without matplotlib)."""

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from anonymizer.plots import plot_f1_by_label, plot_seen_unseen, plot_uncovered  # noqa: E402


def fake_result(f1=0.8):
    strict = {label: {"precision": f1, "recall": f1, "f1": f1, "gold": 10,
                      "predicted": 10, "correct": 8} for label in ("PER", "ORG", "LOC", "ALL")}
    return {"strict": strict, "char_recall": 0.95, "uncovered_chars": 5, "gold_chars": 100}


def fake_seen():
    return {"seen": {"total": 8, "exact": 6, "hidden": 7},
            "unseen": {"total": 2, "exact": 1, "hidden": 2}}


# dev has four versions and test only three, like the real notebook
RESULTS = {"dev": {"baseline": fake_result(0.5), "baseline + repair": fake_result(0.7),
                   "fine-tuned + repair": fake_result(0.9), "both models + repair": fake_result(0.85)},
           "test": {"baseline + repair": fake_result(0.7), "fine-tuned + repair": fake_result(0.9),
                    "both models + repair": fake_result(0.85)}}
SEEN = {split: {v: fake_seen() for v in versions} for split, versions in RESULTS.items()}


def test_f1_chart_writes_a_file(tmp_path):
    plot_f1_by_label(RESULTS, save_to=tmp_path / "f1.png")
    assert (tmp_path / "f1.png").stat().st_size > 1000


def test_uncovered_chart_writes_a_file(tmp_path):
    plot_uncovered(RESULTS, save_to=tmp_path / "u.png")
    assert (tmp_path / "u.png").stat().st_size > 1000


def test_seen_unseen_chart_writes_a_file(tmp_path):
    plot_seen_unseen(SEEN, save_to=tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 1000


def test_a_single_split_also_works(tmp_path):
    plot_f1_by_label({"dev": RESULTS["dev"]}, save_to=tmp_path / "one.png")
    assert (tmp_path / "one.png").exists()


@pytest.mark.parametrize("plot, data", [
    (plot_f1_by_label, {"test": {}}),
    (plot_uncovered, {"test": {}}),
    (plot_seen_unseen, {"test": {}}),
])
def test_an_empty_split_gives_a_clear_error(plot, data):
    with pytest.raises(ValueError, match="no results for"):
        plot(data)
