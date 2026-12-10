"""Run the benchmark matrix and rewrite the results section of the README.

Every (benchmark, embeddings, head) combination in the registries below is run with
`arctica_bench.run`, and its scores, plus the `MissingEmbeddingsWarning` report if `run` issued
one, are stored in `results/results.json`. The README section between the `results:start` and
`results:end` markers is then regenerated from that file, so it always shows every stored
result in the same layout.

By default only combinations without a stored result are run, and only on the fast benchmarks:
those in `SLOW` take from 20 minutes to several hours per combination and run only with
`--slow`. To add an embedding dataset, benchmark or head, add one line to its registry and run
the script again. A benchmark whose factory returns several folds (PASTIS) is cross-validated
with `run_folds`, scored over all its test folds.

`--smoke-test-fraction` runs on a random fraction of each split's samples instead (see `run`),
e.g. to try out new embeddings before a full run; `--embeddings` limits the run to some of them.
Smoke-test scores are stored with their fraction, marked in the README and kept out of its bold
"best"; a later full run replaces them, and a smoke test never replaces a full result.

    uv run python scripts/update_results.py --data-root ~/data         # run missing, update README
    uv run python scripts/update_results.py --data-root ~/data --slow  # also the slow benchmarks
    uv run python scripts/update_results.py --data-root ~/data --rerun # run everything again
    uv run python scripts/update_results.py --render-only              # README from stored results
    uv run python scripts/update_results.py --data-root ~/data --slow \
        --embeddings "OlmoEarth v1.3" --smoke-test-fraction 0.02      # a 2 % smoke test
"""

import argparse
import html
import json
import re
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from arctica_bench import EmbeddingDataset, MissingEmbeddingsWarning, TrainingHead, run
from arctica_bench.benchmarks import (
    PASTIS,
    PLANTEUR,
    AfricaCropMask,
    Benchmark,
    CanadaCropsCoarse,
    CanadaCropsFine,
    DescalsOilPalm,
    EthiopiaCrops,
    GLanCE,
    LCMAPLandCover,
    LCMAPLandUse,
    LUCASLandCover,
    LUCASLandUse,
    TreeSatAIL1,
    TreeSatAIL2,
    TreeSatAIL3,
    USTrees,
)
from arctica_bench.embeddings import (
    AlphaEarthEmbeddingDataset,
    OlmoEarth64EmbeddingDataset,
    OlmoEarthEmbeddingDataset,
    SpheerFMEmbeddingDataset,
    TesseraEmbeddingDataset,
)
from arctica_bench.heads import KNNHead, LinearProbeHead, MLPHead
from arctica_bench.run import run_folds

# PLANTEUR's benchmarks: `held_out` -> (split, test points of the 5 M drawn).
PLANTEUR_VARIANTS: dict[str | None, tuple[str, str]] = {
    None: ("official split", "0.8M"),
    "guadeloupe": ("Guadeloupe held out", "1.3M"),
    "martinique": ("Martinique held out", "1.0M"),
    "guyane": ("Guyane held out", "0.9M"),
    "reunion": ("Réunion held out", "1.5M"),
    "mayotte": ("Mayotte held out", "0.25M"),
}

# The registries: display name -> factory. Their order is the order of the README table.
EMBEDDINGS: dict[str, Callable[[], EmbeddingDataset]] = {
    "AlphaEarth": AlphaEarthEmbeddingDataset,
    "TESSERA v1.0": TesseraEmbeddingDataset,
    "SpheerFM": SpheerFMEmbeddingDataset,
    "OlmoEarth v1.3": OlmoEarthEmbeddingDataset,
    "OlmoEarth v1.3 (64-d)": OlmoEarth64EmbeddingDataset,
}
BENCHMARKS: dict[str, Callable[[Path], Benchmark | Sequence[Benchmark]]] = {
    "TreeSatAI L1 (leaf type, 3 classes)": lambda root: TreeSatAIL1(root, download=True),
    "TreeSatAI L2 (tree group, 10 classes)": lambda root: TreeSatAIL2(root, download=True),
    "TreeSatAI L3 (tree species, 20 classes)": lambda root: TreeSatAIL3(root, download=True),
    # The AlphaEarth evaluation suite.
    "LCMAP land cover (lcmap_lc, 6 classes)": lambda root: LCMAPLandCover(root, download=True),
    "LCMAP land use (lcmap_lu, 6 classes)": lambda root: LCMAPLandUse(root, download=True),
    "LUCAS land cover (lucas_lc, 40 classes)": lambda root: LUCASLandCover(root, download=True),
    "LUCAS land use (lucas_lu, 15 classes)": lambda root: LUCASLandUse(root, download=True),
    "GLanCE land cover (glance, 11 classes)": lambda root: GLanCE(root, download=True),
    "Africa crop mask (africa_crop_mask, 2 classes)": lambda root: AfricaCropMask(
        root, download=True
    ),
    "Canada crops, fine (canada_crops_fine, 24 classes)": lambda root: CanadaCropsFine(
        root, download=True
    ),
    "Canada crops, coarse (canada_crops_coarse, 9 classes)": lambda root: CanadaCropsCoarse(
        root, download=True
    ),
    "Ethiopia crops (ethiopia_crops, 4 classes)": lambda root: EthiopiaCrops(root, download=True),
    "US tree genera (us_trees, 39 classes)": lambda root: USTrees(root, download=True),
    "Oil palm (descals, 3 classes)": lambda root: DescalsOilPalm(root, download=True),
    # The paper's 5-fold cross-validation, scored over all test folds.
    "PASTIS (crop types, 19 classes, 5 folds, ~1M test px per fold)": lambda root: PASTIS(
        root, download=True
    ).folds(),
    # The official split, then each leave-one-island-out fold as a benchmark of its own (the
    # paper reports the mean of their mIoU). All six share one draw of 5 M points, and so one
    # cache entry.
    **{
        f"PLANTEUR, {variant} (tropical crops, 8 classes, ~{test} test px)": partial(
            PLANTEUR, download=True, held_out=held_out
        )
        for held_out, (variant, test) in PLANTEUR_VARIANTS.items()
    },
}
# Benchmarks run only with --slow. Their points are scattered, so nearly every point is a read
# of its own: AlphaEarth manages about 50-65 points a second and TESSERA about 15-20, so a
# single AlphaEarth run takes about 4 min (Canada crops, 15k points) to about an hour (LUCAS,
# 200k+), TESSERA three times as long, for every embeddings and head.
SLOW = {
    "LCMAP land cover (lcmap_lc, 6 classes)",
    "LCMAP land use (lcmap_lu, 6 classes)",
    "LUCAS land cover (lucas_lc, 40 classes)",
    "LUCAS land use (lucas_lu, 15 classes)",
    "GLanCE land cover (glance, 11 classes)",
    "Canada crops, fine (canada_crops_fine, 24 classes)",
    "Canada crops, coarse (canada_crops_coarse, 9 classes)",
    "US tree genera (us_trees, 39 classes)",
    "Oil palm (descals, 3 classes)",
    # Reading the embeddings of its 5 M sampled pixels takes ~15 min per dataset (then cached);
    # KNN takes ~10 min per fold.
    "PASTIS (crop types, 19 classes, 5 folds, ~1M test px per fold)",
    # Likewise for PLANTEUR's 5 M points, read once for all six of its benchmarks.
    *(
        f"PLANTEUR, {v} (tropical crops, 8 classes, ~{t} test px)"
        for v, t in PLANTEUR_VARIANTS.values()
    ),
}
# Embeddings that cover only some benchmarks: they are run on those alone.
COVERS = {
    "SpheerFM": {
        "TreeSatAI L1 (leaf type, 3 classes)",
        "TreeSatAI L2 (tree group, 10 classes)",
        "TreeSatAI L3 (tree species, 20 classes)",
        "PASTIS (crop types, 19 classes, 5 folds, ~1M test px per fold)",
    },
}
HEADS: dict[str, Callable[[], TrainingHead]] = {
    "KNN (k=5)": KNNHead,
    "Linear probe": LinearProbeHead,
    "MLP (100)": MLPHead,
}

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "results.json"
README = REPO / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def result_key(benchmark: str, embeddings: str, head: str) -> str:
    return f"{benchmark} | {embeddings} | {head}"


def git_commit() -> str:
    """The short commit of the code, `-dirty` if `arctica_bench` has local changes.

    "unknown" outside a git checkout (e.g. a downloaded archive).
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain", "--", "arctica_bench") else "")
    except OSError, subprocess.CalledProcessError:
        return "unknown"


def run_one(
    dataset: EmbeddingDataset,
    benchmark: Benchmark | Sequence[Benchmark],
    make_head: Callable[[], TrainingHead],
    cache_root: Path | None = None,
    smoke_test_fraction: float = 1.0,
) -> tuple[dict[str, float], str | None]:
    """Run one combination; return its metrics and `run`'s missing-embeddings report, if any."""
    kwargs: dict[str, Any] = {"cache_root": cache_root, "smoke_test_fraction": smoke_test_fraction}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if isinstance(benchmark, Benchmark):
            metrics = run(dataset, benchmark, make_head(), **kwargs)
        else:
            metrics = run_folds(dataset, benchmark, make_head, **kwargs)
    report = None
    for w in caught:
        if issubclass(w.category, MissingEmbeddingsWarning):
            report = str(w.message)
        else:  # pass everything else on (e.g. convergence warnings)
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if report:
        print(report, file=sys.stderr)
    return metrics, report


def smoke_test_fraction(result: dict[str, Any]) -> float:
    """The fraction of samples a stored result was run on: 1 for a full run."""
    return result.get("smoke_test_fraction", 1.0)


def run_matrix(
    data_root: Path,
    results: dict[str, Any],
    rerun: bool,
    slow: bool,
    cache_root: Path | None = None,
    embeddings_names: Sequence[str] | None = None,
    smoke_fraction: float = 1.0,
) -> None:
    for embeddings, make_dataset in EMBEDDINGS.items():
        if embeddings_names is not None and embeddings not in embeddings_names:
            continue
        for benchmark, make_benchmark in BENCHMARKS.items():
            if benchmark in SLOW and not slow:
                continue
            if benchmark not in COVERS.get(embeddings, BENCHMARKS):
                continue
            for head, make_head in HEADS.items():
                key = result_key(benchmark, embeddings, head)
                if key in results:
                    # A full run replaces smoke tests; a smoke test never replaces a full result.
                    stored_fraction = smoke_test_fraction(results[key])
                    if smoke_fraction < 1 and stored_fraction == 1:
                        continue
                    if not rerun and stored_fraction >= smoke_fraction:
                        continue
                print(f"running {key}", file=sys.stderr, flush=True)
                start = time.time()
                metrics, report = run_one(
                    make_dataset(), make_benchmark(data_root), make_head, cache_root, smoke_fraction
                )
                results[key] = {
                    "benchmark": benchmark,
                    "embeddings": embeddings,
                    "head": head,
                    "metrics": metrics,
                    "missing_embeddings": report,
                    "seconds": round(time.time() - start, 1),
                    "commit": git_commit(),
                    "date": datetime.now(UTC).date().isoformat(),
                }
                if smoke_fraction < 1:
                    results[key]["smoke_test_fraction"] = smoke_fraction
                save(results)  # keep finished results if a later run fails


def load() -> dict[str, Any]:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save(results: dict[str, Any]) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


# Scores whose embedding dataset misses more than this fraction of samples are marked ⚠️.
SPARSE = 0.1


def missing_samples(result: dict[str, Any]) -> float:
    """The fraction of samples without an embedding, from the result's missing-embeddings report."""
    report = result["missing_embeddings"]
    m = re.search(r"affecting [\d,]+ / [\d,]+ \(([\d.]+)%\) samples", report or "")
    return float(m.group(1)) / 100 if m else 0.0


def render(results: dict[str, Any]) -> str:
    """The README results section: one table with a row per benchmark and head.

    Each embedding dataset is a column. A benchmark's rows show a single metric: the first one
    in `_metric_order` that the benchmark reports. The best score in each row is bold, so each
    head compares the embeddings like for like.
    """
    order = {name: i for i, name in enumerate([*EMBEDDINGS, *BENCHMARKS, *HEADS])}

    def rank(name: str) -> int:
        return order.get(name, len(order))

    embeddings = sorted({r["embeddings"] for r in results.values()}, key=rank)
    benchmarks = sorted({r["benchmark"] for r in results.values()}, key=rank)
    heads = sorted({r["head"] for r in results.values()}, key=rank)
    by_key = {(r["benchmark"], r["embeddings"], r["head"]): r for r in results.values()}
    metrics = {
        b: min(
            (m for (b2, _, _), r in by_key.items() if b2 == b for m in r["metrics"]),
            key=_metric_order,
        )
        for b in benchmarks
    }

    def score(benchmark: str, emb: str, head: str) -> float | None:
        r = by_key.get((benchmark, emb, head))
        return r["metrics"].get(metrics[benchmark]) if r else None

    def smoke(benchmark: str, emb: str, head: str) -> bool:
        r = by_key.get((benchmark, emb, head))
        return r is not None and smoke_test_fraction(r) < 1

    def sparse(benchmark: str, emb: str, head: str) -> bool:
        r = by_key.get((benchmark, emb, head))
        return r is not None and missing_samples(r) > SPARSE

    def report(benchmark: str, emb: str) -> str | None:
        """The missing-embeddings report: it depends on the samples, not on the head."""
        return next(
            (r["missing_embeddings"] for h in heads if (r := by_key.get((benchmark, emb, h)))),
            None,
        )

    def warnings_for(benchmark: str) -> list[str]:
        """Why scores of this benchmark aren't a fair comparison, one line per embeddings."""
        out = []
        for emb in embeddings:
            rs = [r for h in heads if (r := by_key.get((benchmark, emb, h)))]
            if not rs:
                continue
            reasons = []
            fractions = sorted({smoke_test_fraction(r) for r in rs if smoke_test_fraction(r) < 1})
            if fractions:
                reasons.append(
                    f"smoke test on {' or '.join(f'{f:.0%}' for f in fractions)} of each"
                    " split's samples, so rough; a full run replaces it"
                )
            missing = max(missing_samples(r) for r in rs)
            if missing > SPARSE:
                reasons.append(
                    f"no embedding for {missing:.0%} of the samples, so scored on the rest only"
                )
            if reasons:
                out.append(f"⚠️ <b>{emb}</b>: {'; '.join(reasons)}.")
        return out

    n = len(heads)
    width = 3 + len(embeddings)
    table = [
        "<table>",
        "  <thead>",
        "    <tr><th>Benchmark</th><th>Metric</th><th>Head</th>"
        + "".join(f"<th>{emb}</th>" for emb in embeddings)
        + "</tr>",
        "  </thead>",
        "  <tbody>",
    ]
    for b in benchmarks:
        for i, h in enumerate(heads):
            # Rounded as shown, so scores that look equal are bold together.
            scores = [
                None if (s := score(b, emb, h)) is None else round(s, 3) for emb in embeddings
            ]
            smokes = [smoke(b, emb, h) for emb in embeddings]
            # Smoke-test scores don't compete for best: they come from a fraction of the data.
            best = max(
                (s for s, sm in zip(scores, smokes, strict=True) if s is not None and not sm),
                default=None,
            )
            cells = []
            sparses = [sparse(b, emb, h) for emb in embeddings]
            for s, sm, sp in zip(scores, smokes, sparses, strict=True):
                text = "–" if s is None else f"{s:.3f}"
                if s is not None and not sm and s == best:
                    text = f"<b>{text}</b>"
                if s is not None and (sm or sp):
                    text += " ⚠️"
                cells.append(f'<td align="right">{text}</td>')
            first = (
                f'<td rowspan="{n}">{_short(b)}</td>'
                f'<td rowspan="{n}">{_metric_label(metrics[b])}</td>'
                if i == 0
                else ""
            )
            table.append(f"    <tr>{first}<td>{h}</td>{''.join(cells)}</tr>")
        # Under the benchmark's rows: why some of its scores aren't comparable, and the
        # missing-embeddings reports, folded away.
        notes = warnings_for(b)
        reports = [(emb, r) for emb in embeddings if (r := report(b, emb))]
        if reports:
            notes.append(
                "<details><summary>Missing embeddings: "
                + ", ".join(
                    f"{emb}{' (smoke test)' if smoke(b, emb, heads[0]) else ''}"
                    for emb, _ in reports
                )
                + "</summary><pre>"
                # No blank lines: one would end the HTML block and break the table.
                + "\n—\n".join(html.escape(r) for _, r in reports)
                + "</pre></details>"
            )
        if notes:
            table.append(f'    <tr><td colspan="{width}">{"<br>".join(notes)}</td></tr>')
    table += ["  </tbody>", "</table>"]

    lines = [
        START,
        "",
        "<!-- Generated by scripts/update_results.py from results/results.json;"
        " do not edit by hand. -->",
        "",
        "Test-split scores of each head trained on frozen embeddings. The best score in each row"
        " is bold, and – means not run. Each benchmark shows one metric, macro F1 where it"
        " reports it; every metric is in `results/results.json`, including balanced accuracy,"
        " the AlphaEarth paper's metric, for its evaluations and mIoU for PASTIS and PLANTEUR."
        " Samples an embedding dataset has no embedding for are left out of training and"
        " scoring.",
        "",
        f"⚠️ marks a score that isn't a fair comparison with the rest of its row: a smoke test on"
        f" a fraction of the samples, or embeddings missing for more than {SPARSE:.0%} of the"
        " samples. The line under the benchmark says which, and folds away `run()`'s report"
        " of the samples without embeddings.",
        "",
        *table,
    ]
    commits = sorted({r["commit"] for r in results.values()})
    dates = sorted({r["date"] for r in results.values()})
    lines += [
        "",
        f"Run on {dates[0]}{f' to {dates[-1]}' if len(dates) > 1 else ''}"
        f" at commit {', '.join(f'`{c}`' for c in commits)}.",
        "",
        END,
    ]
    return "\n".join(lines)


def _short(benchmark: str) -> str:
    """A benchmark's display name without its parenthesised details, for column headers."""
    return benchmark.split(" (")[0]


def _metric_order(name: str) -> tuple[int, str]:
    preferred = ["f1_macro", "balanced_accuracy", "accuracy", "miou", "f1_weighted"]
    return (preferred.index(name) if name in preferred else len(preferred), name)


def _metric_label(name: str) -> str:
    labels = {
        "balanced_accuracy": "Balanced accuracy",
        "accuracy": "Accuracy",
        "miou": "mIoU",
        "f1_macro": "F1 (macro)",
        "f1_weighted": "F1 (weighted)",
    }
    return labels.get(name, name)


def write_readme(section: str) -> None:
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"README.md needs a results section between {START} and {END}")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    README.write_text(before + section + after)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the benchmark matrix and update the README.")
    parser.add_argument("--data-root", type=Path, help="where benchmark data is (downloaded)")
    parser.add_argument("--rerun", action="store_true", help="rerun stored combinations too")
    parser.add_argument("--slow", action="store_true", help="also run the slow benchmarks")
    parser.add_argument("--cache-root", type=Path, help="where to cache embeddings (optional)")
    parser.add_argument("--render-only", action="store_true", help="only rewrite the README")
    parser.add_argument(
        "--embeddings", nargs="+", choices=list(EMBEDDINGS), help="run only these embeddings"
    )
    parser.add_argument(
        "--smoke-test-fraction",
        type=float,
        default=1.0,
        help="run on this fraction of each split's samples (results are marked as smoke tests)",
    )
    args = parser.parse_args()

    results = load()
    if not args.render_only:
        if args.data_root is None:
            parser.error("--data-root is required unless --render-only")
        cache_root = args.cache_root.expanduser() if args.cache_root else None
        run_matrix(
            args.data_root.expanduser(),
            results,
            args.rerun,
            args.slow,
            cache_root,
            args.embeddings,
            args.smoke_test_fraction,
        )
    if not results:
        raise SystemExit("no results to render")
    write_readme(render(results))
    print(f"README.md updated from {len(results)} results", file=sys.stderr)


if __name__ == "__main__":
    main()
