"""Plot the stored results as a dot plot: one row per benchmark, one panel per head.

Reads `results/results.json` (written by `update_results.py`) and writes a light and a dark
PNG, which the README shows with a `<picture>` element so GitHub picks the one matching the
reader's theme. Each dot is one embedding dataset's score in the metric the README table shows
for that benchmark (macro F1 where it reports it). Hollow dots are the scores the table marks
⚠️ (smoke tests, or embeddings missing for over 10% of the samples), which aren't a fair
comparison with the rest of their row; the legend names only the reasons that occur.

    uv run python scripts/plot_results.py                  # docs/results-{light,dark}.png
    uv run python scripts/plot_results.py --out-dir plots  # elsewhere
"""

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from update_results import (  # noqa: E402
    BENCHMARKS,
    EMBEDDINGS,
    HEADS,
    REPO,
    SPARSE,
    _metric_label,
    _metric_order,
    _short,
    load,
    missing_samples,
    smoke_test_fraction,
)


@dataclass(frozen=True)
class Theme:
    surface: str
    text: str
    muted: str
    grid: str
    band: str
    series: tuple[str, ...]


# Categorical slots in a fixed order, each with its own marker so a model never depends on
# colour alone. The dark theme uses the same hues stepped for a dark surface.
THEMES = {
    "light": Theme(
        surface="#ffffff",
        text="#191919",
        muted="#666666",
        grid="#e6e6e6",
        band="#f5f5f5",
        series=("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"),
    ),
    "dark": Theme(
        surface="#0d1117",  # GitHub's dark page, so the image blends in
        text="#efefef",
        muted="#9c9c9c",
        grid="#2a2f36",
        band="#161b22",
        series=("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"),
    ),
}
MARKERS = ("o", "s", "D", "^", "v", "P", "X")

# Benchmarks are grouped by source, in the README's order; a group is the name's first word.
GROUP_NAMES = {
    "TreeSatAI": "TreeSatAI",
    "PASTIS": "PASTIS",
    "PLANTEUR,": "PLANTEUR",
}
AEF = "AlphaEarth evaluations"


def group(benchmark: str) -> str:
    return GROUP_NAMES.get(benchmark.split()[0], AEF)


def label(benchmark: str) -> str:
    """Row label: the README's short name, without the group the panel already shows."""
    short = _short(benchmark)
    if short.startswith("PLANTEUR, "):
        return short.removeprefix("PLANTEUR, ")
    if short.startswith("PASTIS"):
        return "5-fold CV"
    return short


def ordered(names: Iterable[str], registry: Iterable[str]) -> list[str]:
    rank = {name: i for i, name in enumerate(registry)}
    return sorted(set(names), key=lambda n: rank.get(n, len(rank)))


def unfair(result: dict[str, Any]) -> bool:
    return smoke_test_fraction(result) < 1 or missing_samples(result) > SPARSE


def plot(results: dict[str, Any], theme: Theme, path: Path) -> None:
    rows = list(results.values())
    embeddings = ordered((r["embeddings"] for r in rows), EMBEDDINGS)
    benchmarks = ordered((r["benchmark"] for r in rows), BENCHMARKS)
    heads = ordered((r["head"] for r in rows), HEADS)
    if len(embeddings) > len(MARKERS):
        raise SystemExit(f"at most {len(MARKERS)} embedding datasets can be told apart")
    by_key = {(r["benchmark"], r["embeddings"], r["head"]): r for r in rows}
    metric = {
        b: min((m for r in rows if r["benchmark"] == b for m in r["metrics"]), key=_metric_order)
        for b in benchmarks
    }
    metrics = {metric[b] for b in benchmarks}

    # y positions, top to bottom, with a gap between groups.
    y: dict[str, float] = {}
    groups: list[tuple[str, float, float]] = []
    pos = 0.0
    for b in benchmarks:
        if y and group(b) != group(list(y)[-1]):
            pos += 0.9
        y[b] = pos
        if not groups or groups[-1][0] != group(b):
            groups.append((group(b), pos, pos))
        groups[-1] = (groups[-1][0], groups[-1][1], pos)
        pos += 1

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.muted,
            "xtick.color": theme.muted,
            "ytick.color": theme.text,
        }
    )
    height = 1.6 + 0.3 * pos
    fig, axes = plt.subplots(
        1, len(heads), figsize=(4.2 * len(heads) + 2.4, height), sharey=True, squeeze=False
    )
    fig.patch.set_facecolor(theme.surface)
    axs: list[Axes] = list(axes[0])

    for ax, head in zip(axs, heads, strict=True):
        ax.set_facecolor(theme.surface)
        for _, top, bottom in groups[::2]:
            ax.axhspan(top - 0.5, bottom + 0.5, color=theme.band, zorder=0, lw=0)
        ax.grid(axis="x", color=theme.grid, lw=0.8, zorder=1)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

        for b in benchmarks:
            scores = [
                (i, r["metrics"].get(metric[b]), unfair(r))
                for i, e in enumerate(embeddings)
                if (r := by_key.get((b, e, head))) is not None
            ]
            fair = [s for _, s, u in scores if s is not None and not u]
            if len(fair) > 1:
                ax.plot(
                    [min(fair), max(fair)],
                    [y[b]] * 2,
                    color=theme.grid,
                    lw=3,
                    zorder=2,
                    solid_capstyle="round",
                )
            for i, score, is_unfair in scores:
                if score is None:
                    continue
                colour = theme.series[i]
                ax.scatter(
                    score,
                    y[b],
                    s=46,
                    marker=MARKERS[i],
                    facecolor=theme.surface if is_unfair else colour,
                    edgecolor=colour,
                    linewidth=1.6 if is_unfair else 1.0,
                    zorder=4 if is_unfair else 3,
                )
            if fair:
                # After the rightmost dot, so a hollow dot further right can't hide it.
                right = max(s for _, s, _ in scores if s is not None)
                ax.annotate(
                    f"{max(fair):.2f}",
                    (right, y[b]),
                    xytext=(9, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    color=theme.muted,
                )

        ax.set_title(head, color=theme.text, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlim(0, 1.06)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
        ax.set_xlabel(" / ".join(sorted(_metric_label(m) for m in metrics)), fontsize=9)

    first = axs[0]
    first.set_yticks(list(y.values()), [label(b) for b in y])
    first.set_ylim(pos - 0.5, -0.5)
    for name, top, bottom in groups:
        first.annotate(
            name,
            (0, (top + bottom) / 2),
            xycoords=("axes fraction", "data"),
            xytext=(-170, 0),
            textcoords="offset points",
            rotation=90,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=theme.muted,
        )

    handles = [
        Line2D([], [], marker=MARKERS[i], ls="", ms=7, color=theme.series[i], label=e)
        for i, e in enumerate(embeddings)
    ]
    # Name only the reasons that occur, so the legend doesn't mention smoke tests needlessly.
    reasons = [
        reason
        for reason, applies in (
            ("smoke test", any(smoke_test_fraction(r) < 1 for r in rows)),
            (">10% missing", any(missing_samples(r) > SPARSE for r in rows)),
        )
        if applies
    ]
    if reasons:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                ms=7,
                mfc=theme.surface,
                mec=theme.muted,
                label=f"not a fair comparison ({' or '.join(reasons)})",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.78 / height),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        handletextpad=0.3,
        columnspacing=1.4,
        labelcolor=theme.text,
    )
    fig.suptitle(
        "Frozen embeddings, lightweight heads: test scores per benchmark",
        x=0.01,
        y=1 - 0.18 / height,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=theme.text,
    )
    fig.text(
        0.01,
        1 - 0.5 / height,
        "Grey bars span the fair scores in a row; the number is the best of them.",
        ha="left",
        fontsize=9,
        color=theme.muted,
    )
    fig.subplots_adjust(
        left=0.2, right=0.985, top=1 - 1.6 / height, bottom=0.55 / height, wspace=0.08
    )
    fig.savefig(path, dpi=200, facecolor=theme.surface)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the stored results as a dot plot.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "docs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = load()
    for name, theme in THEMES.items():
        path = args.out_dir / f"results-{name}.png"
        plot(results, theme, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
