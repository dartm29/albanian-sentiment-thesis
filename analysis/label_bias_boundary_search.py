#!/usr/bin/env python3
"""Check whether validation-selected label-bias constants hit search boundaries.

The script reads retained candidate-label scores stored separately from the
repository, then writes aggregate search results only. The positive-label
constant is fixed at zero. Negative and neutral constants are selected by
validation macro-F1 under the recorded tie rule for each experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from repository_paths import add_library_root_argument, resolve_library_root


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("positive", "negative", "neutral")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
DEFAULT_RANGES = (4.0, 8.0, 12.0, 20.0)
DEFAULT_STEP = 0.25
DEFAULT_INPUTS = (
    (
        "ALB-QWEN-CHRF6-ADJ-01",
        Path("B_albana_validation_scored.csv"),
        "library",
        "first optimum in ascending search order",
    ),
    (
        "EDU-QWEN-STATIC6-ADJ",
        Path(
            "EDU-QWEN-STATIC6-EXPANDED-01/"
            "EDU_QWEN_STATIC6_recovery_bundle/"
            "EDU_QWEN_STATIC6_validation_scored_recovery.csv"
        ),
        "library",
        "first optimum in ascending search order",
    ),
    (
        "XDOM-QWEN-A2E-01",
        Path("B_albana_validation_scored.csv"),
        "library",
        "first optimum in ascending search order",
    ),
    (
        "XDOM-QWEN-E2A-01",
        Path(
            "XDOM-QWEN-E2A-A100-FULLRERUN-01/"
            "XDOM_QWEN_E2A_A100_full_validation_scored.csv"
        ),
        "project_private",
        "minimum squared bias magnitude among validation optima",
    ),
)
DEFAULT_OUTPUT = Path("docs/LABEL_BIAS_BOUNDARY_SEARCH.csv")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_scores(path: Path) -> tuple[np.ndarray, np.ndarray]:
    required = {"label_name", *(f"score_{label}" for label in LABELS)}
    gold: list[int] = []
    scores: list[list[float]] = []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing required columns: {sorted(missing)}")

        for row_number, row in enumerate(reader, start=2):
            label = row["label_name"].strip().lower()
            if label not in LABEL_TO_ID:
                raise ValueError(f"invalid label at CSV row {row_number}: {label!r}")
            gold.append(LABEL_TO_ID[label])
            scores.append([float(row[f"score_{name}"]) for name in LABELS])

    if not gold:
        raise ValueError("validation-score file contains no observations")
    return np.asarray(gold, dtype=np.int8), np.asarray(scores, dtype=np.float64)


def classification_metrics(
    gold: np.ndarray,
    predicted: np.ndarray,
) -> tuple[float, float, float]:
    class_f1: list[float] = []
    class_support: list[int] = []

    for class_id in range(len(LABELS)):
        true_positive = int(np.sum((gold == class_id) & (predicted == class_id)))
        false_positive = int(np.sum((gold != class_id) & (predicted == class_id)))
        false_negative = int(np.sum((gold == class_id) & (predicted != class_id)))
        support = int(np.sum(gold == class_id))
        denominator = 2 * true_positive + false_positive + false_negative
        class_f1.append((2 * true_positive / denominator) if denominator else 0.0)
        class_support.append(support)

    accuracy = float(np.mean(gold == predicted))
    macro_f1 = float(np.mean(class_f1))
    weighted_f1 = float(np.average(class_f1, weights=class_support))
    return accuracy, macro_f1, weighted_f1


def search_range(
    gold: np.ndarray,
    raw_scores: np.ndarray,
    limit: float,
    step: float,
    selection_rule: str,
) -> dict[str, object]:
    units = int(round(limit / step))
    values = np.arange(-units, units + 1, dtype=np.int32) * step
    best_macro_f1 = -1.0
    best_rows: list[tuple[float, float, float, float]] = []

    for negative_bias in values:
        negative_adjusted = raw_scores.copy()
        negative_adjusted[:, 1] += negative_bias

        for neutral_bias in values:
            adjusted = negative_adjusted.copy()
            adjusted[:, 2] += neutral_bias
            predicted = np.argmax(adjusted, axis=1)
            accuracy, macro_f1, weighted_f1 = classification_metrics(gold, predicted)

            if macro_f1 > best_macro_f1 + 1e-15:
                best_macro_f1 = macro_f1
                best_rows = [(float(negative_bias), float(neutral_bias), accuracy, weighted_f1)]
            elif abs(macro_f1 - best_macro_f1) <= 1e-15:
                best_rows.append((float(negative_bias), float(neutral_bias), accuracy, weighted_f1))

    if selection_rule == "minimum squared bias magnitude among validation optima":
        selected = min(
            best_rows,
            key=lambda row: (
                row[0] ** 2 + row[1] ** 2,
                max(abs(row[0]), abs(row[1])),
                row[0],
                row[1],
            ),
        )
    elif selection_rule == "first optimum in ascending search order":
        selected = best_rows[0]
    else:
        raise ValueError(f"unknown selection rule: {selection_rule}")

    negative_bias, neutral_bias, accuracy, weighted_f1 = selected
    return {
        "search_min": -limit,
        "search_max": limit,
        "step": step,
        "positive_bias": 0.0,
        "negative_bias": negative_bias,
        "neutral_bias": neutral_bias,
        "validation_accuracy": accuracy,
        "validation_macro_f1": best_macro_f1,
        "validation_weighted_f1": weighted_f1,
        "optimum_tie_count": len(best_rows),
        "selection_rule": selection_rule,
        "optimum_is_interior": str(
            abs(negative_bias) < limit and abs(neutral_bias) < limit
        ).lower(),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_library_root_argument(parser)
    parser.add_argument(
        "--input",
        action="append",
        nargs=2,
        metavar=("EXPERIMENT_ID", "RELATIVE_PATH"),
        help=(
            "Validation-score input. Repeat for multiple experiments. "
            "Defaults to the retained Qwen settings with recovered validation scores."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--limits",
        type=float,
        nargs="+",
        default=DEFAULT_RANGES,
        help="Symmetric search limits to evaluate.",
    )
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    args = parser.parse_args()

    if args.step <= 0:
        parser.error("--step must be positive")
    if any(limit <= 0 for limit in args.limits):
        parser.error("all --limits values must be positive")

    library_root = resolve_library_root(parser, args.library_root)
    inputs = (
        [
            (
                experiment_id,
                Path(relative_path),
                "library",
                "first optimum in ascending search order",
            )
            for experiment_id, relative_path in args.input
        ]
        if args.input
        else list(DEFAULT_INPUTS)
    )
    rows: list[dict[str, object]] = []

    for experiment_id, input_relative, source_scope, selection_rule in inputs:
        if source_scope == "project_private":
            input_path = PROJECT_ROOT / "private" / "evidence" / input_relative
            source_relative_path = Path("private/evidence") / input_relative
        elif source_scope == "library":
            input_path = library_root / input_relative
            source_relative_path = input_relative
        else:
            raise ValueError(f"unknown source scope: {source_scope}")
        if not input_path.is_file():
            parser.error(f"validation-score file does not exist: {input_path}")

        gold, scores = read_scores(input_path)
        source_hash = file_sha256(input_path)
        for limit in args.limits:
            result = search_range(gold, scores, limit, args.step, selection_rule)
            rows.append({
                "experiment_id": experiment_id,
                "source_relative_path": source_relative_path.as_posix(),
                "source_sha256": source_hash,
                "n": len(gold),
                **result,
            })

    write_csv(args.output, rows)
    for row in rows:
        print(
            f"{row['experiment_id']}: "
            f"[{row['search_min']:.2f}, {row['search_max']:.2f}] "
            f"bias=(0, {row['negative_bias']:.2f}, {row['neutral_bias']:.2f}) "
            f"macro-F1={row['validation_macro_f1']:.12f} "
            f"interior={row['optimum_is_interior']} "
            f"ties={row['optimum_tie_count']}"
        )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
