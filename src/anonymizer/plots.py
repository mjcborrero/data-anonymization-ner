"""Charts for the evaluation results (needs matplotlib: pip install -e ".[notebook]").

Inputs are the dicts returned by `evaluation.evaluate` and `evaluation.seen_report`,
collected per split and per version:

    results = {"dev": {"baseline": evaluate(...), ...}, "test": {...}}
    seen    = {"dev": {"baseline": seen_report(...), ...}, "test": {...}}
"""

# One fixed colour per version (colour-blind-safe), so a version looks the same in every chart.
COLORS = {
    "baseline": "#999999",
    "baseline + repair": "#56B4E9",
    "fine-tuned + repair": "#E69F00",
    "both models + repair": "#009E73",
}
LABELS = ["PER", "ORG", "LOC", "ALL"]


def _plt():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": 0.25, "font.size": 10})
    return plt


def _versions(results_split):
    return [v for v in COLORS if v in results_split] + \
           [v for v in results_split if v not in COLORS]


def _check(data):
    """Fail early, with a clear message, when a split has no results yet."""
    empty = [split for split, versions in data.items() if not versions]
    if empty:
        raise ValueError(
            f"no results for {empty}: run the evaluation cell for that split first "
            "(for the test set, RUN_TEST must be True and its results must be stored)")


def _legend(fig, splits_data):
    """One legend below the charts, listing every version used in any panel."""
    from matplotlib.patches import Patch

    names = []
    for split in splits_data.values():
        names += [v for v in _versions(split) if v not in names]
    fig.legend(handles=[Patch(color=COLORS.get(v), label=v) for v in names],
               loc="lower center", ncol=len(names), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))


def _finish(fig, save_to):
    if save_to:
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
    return fig


def plot_f1_by_label(results, save_to=None):
    """Strict F1 for PER, ORG, LOC and all labels, one panel per split."""
    _check(results)
    plt = _plt()
    splits = list(results)
    fig, axes = plt.subplots(1, len(splits), figsize=(5.6 * len(splits), 4), sharey=True)
    axes = [axes] if len(splits) == 1 else list(axes)
    for ax, split in zip(axes, splits):
        versions = _versions(results[split])
        width = 0.8 / len(versions)
        for i, version in enumerate(versions):
            values = [results[split][version]["strict"][label]["f1"] for label in LABELS]
            xs = [j + (i - (len(versions) - 1) / 2) * width for j in range(len(LABELS))]
            bars = ax.bar(xs, values, width * 0.92, label=version, color=COLORS.get(version))
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=7)
        golds = [results[split][versions[0]]["strict"][label]["gold"] for label in LABELS]
        ax.set_xticks(range(len(LABELS)))
        ax.set_xticklabels([f"{l}\n(n={g})" for l, g in zip(LABELS, golds)])
        ax.set_title(f"{split}: strict F1 by label")
        ax.set_ylim(0, 1.08)
    axes[0].set_ylabel("F1 (exact start, end and label)")
    _legend(fig, results)
    return _finish(fig, save_to)


def plot_uncovered(results, save_to=None):
    """Share of the labeled characters left visible (lower is better), per version."""
    _check(results)
    plt = _plt()
    splits = list(results)
    fig, axes = plt.subplots(1, len(splits), figsize=(5.6 * len(splits), 3.4), sharex=True)
    axes = [axes] if len(splits) == 1 else list(axes)
    for ax, split in zip(axes, splits):
        versions = _versions(results[split])[::-1]
        values = [100 * results[split][v]["uncovered_chars"] / results[split][v]["gold_chars"]
                  for v in versions]
        counts = [results[split][v]["uncovered_chars"] for v in versions]
        bars = ax.barh(versions, values, color=[COLORS.get(v) for v in versions])
        for bar, value, count in zip(bars, values, counts):
            ax.text(value + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f}%  ({count} chars)", va="center", fontsize=8)
        ax.set_title(f"{split}: labeled characters left visible")
        ax.set_xlabel("% of labeled characters not covered (lower is better)")
        ax.set_xlim(0, max(max(values) * 1.5, 1))
    fig.tight_layout()
    return _finish(fig, save_to)


def plot_seen_unseen(seen, save_to=None):
    """Entities fully hidden, split into names seen in training and unseen, per version."""
    _check(seen)
    plt = _plt()
    splits = list(seen)
    fig, axes = plt.subplots(1, len(splits), figsize=(5.6 * len(splits), 4), sharey=True)
    axes = [axes] if len(splits) == 1 else list(axes)
    for ax, split in zip(axes, splits):
        versions = _versions(seen[split])
        groups = ["seen", "unseen"]
        width = 0.8 / len(versions)
        for i, version in enumerate(versions):
            values = [100 * seen[split][version][g]["hidden"] / max(seen[split][version][g]["total"], 1)
                      for g in groups]
            xs = [j + (i - (len(versions) - 1) / 2) * width for j in range(len(groups))]
            bars = ax.bar(xs, values, width * 0.92, label=version, color=COLORS.get(version))
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.0f}",
                        ha="center", va="bottom", fontsize=7)
        totals = [seen[split][versions[0]][g]["total"] for g in groups]
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{g}\n(n={t})" for g, t in zip(groups, totals)])
        ax.set_title(f"{split}: entities fully hidden")
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("% of entities with every character covered")
    _legend(fig, seen)
    return _finish(fig, save_to)
