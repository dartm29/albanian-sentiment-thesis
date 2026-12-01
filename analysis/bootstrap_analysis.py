#!/usr/bin/env python3
"""Bootstrap uncertainty and paired comparisons for the thesis experiments.

The script reads retained row-level predictions stored separately from the
repository, then writes aggregate results only. Bootstrap sampling is
stratified by the gold label. Paired comparisons use the same resampled
observations for both systems.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import audit_experiments as audit
from repository_paths import add_library_root_argument, resolve_library_root


LABEL_TO_ID = {label: index for index, label in enumerate(audit.LABELS)}
BOOTSTRAP_SEED = 20260927
DEFAULT_RESAMPLES = 10_000


PAIRED_COMPARISONS = (
    ("RQ1-LABSE-vs-XLMR", "RQ1", "EDU-LABSE-SVM-01", "EDU-XLMR-FT-01", "LaBSE SVM minus XLM-RoBERTa"),
    ("RQ1-LABSEFT-vs-XLMR", "RQ1", "EDU-LABSE-FT-01", "EDU-XLMR-FT-01", "Fine-tuned LaBSE minus XLM-RoBERTa"),
    ("RQ1-LABSEFT-vs-LABSE", "RQ1", "EDU-LABSE-FT-01", "EDU-LABSE-SVM-01", "Fine-tuned LaBSE minus LaBSE SVM"),
    ("RQ1-LABSEFT-vs-E5", "RQ1", "EDU-LABSE-FT-01", "EDU-E5-FT-01", "Fine-tuned LaBSE minus multilingual-E5"),
    ("RQ1-LABSEFT-vs-QWEN", "RQ1", "EDU-LABSE-FT-01", "EDU-QWEN-STATIC6-ADJ", "Fine-tuned LaBSE minus Qwen static adjusted"),
    ("RQ1-E5-vs-XLMR", "RQ1", "EDU-E5-FT-01", "EDU-XLMR-FT-01", "multilingual-E5 minus XLM-RoBERTa"),
    ("RQ1-QWEN-vs-XLMR", "RQ1", "EDU-QWEN-STATIC6-ADJ", "EDU-XLMR-FT-01", "Qwen static adjusted minus XLM-RoBERTa"),
    ("RQ1-E5-vs-LABSE", "RQ1", "EDU-E5-FT-01", "EDU-LABSE-SVM-01", "multilingual-E5 minus LaBSE SVM"),
    ("RQ1-QWEN-vs-LABSE", "RQ1", "EDU-QWEN-STATIC6-ADJ", "EDU-LABSE-SVM-01", "Qwen static adjusted minus LaBSE SVM"),
    ("RQ1-QWEN-vs-E5", "RQ1", "EDU-QWEN-STATIC6-ADJ", "EDU-E5-FT-01", "Qwen static adjusted minus multilingual-E5"),
    ("RQ2-CHRFP-RAW-vs-STATIC", "RQ2 demonstration selection", "EDU-QWEN-CHRFP6-RAW", "EDU-QWEN-STATIC6-RAW", "Custom chrF++ raw minus static six-shot raw"),
    ("RQ2-CBAL-RAW-vs-STATIC", "RQ2 demonstration selection", "EDU-QWEN-CBAL6-RAW", "EDU-QWEN-STATIC6-RAW", "Class-balanced chrF++ raw minus static six-shot raw"),
    ("RQ2-SACRE-RAW-vs-STATIC", "RQ2 demonstration selection", "EDU-QWEN-SACRE6-RAW", "EDU-QWEN-STATIC6-RAW", "chrF++ (SacreBLEU) raw minus static six-shot raw"),
    ("RQ2-CHRFP-ADJ-vs-STATIC", "RQ2 complete prediction settings", "EDU-QWEN-CHRFP6-ADJ", "EDU-QWEN-STATIC6-ADJ", "Custom chrF++ adjusted minus static six-shot adjusted"),
    ("RQ2-CBAL-ADJ-vs-STATIC", "RQ2 complete prediction settings", "EDU-QWEN-CBAL6-ADJ", "EDU-QWEN-STATIC6-ADJ", "Class-balanced chrF++ adjusted minus static six-shot adjusted"),
    ("RQ2-SACRE-ADJ-vs-STATIC", "RQ2 complete prediction settings", "EDU-QWEN-SACRE6-ADJ", "EDU-QWEN-STATIC6-ADJ", "chrF++ (SacreBLEU) adjusted minus static six-shot adjusted"),
    ("RQ2-STATIC-ADJ-vs-RAW", "RQ2", "EDU-QWEN-STATIC6-ADJ", "EDU-QWEN-STATIC6-RAW", "Static six-shot adjusted minus unadjusted"),
    ("RQ2-CHRFP-ADJ-vs-RAW", "RQ2 label-bias adjustment", "EDU-QWEN-CHRFP6-ADJ", "EDU-QWEN-CHRFP6-RAW", "Custom chrF++ adjusted minus unadjusted"),
    ("RQ2-CBAL-ADJ-vs-RAW", "RQ2 label-bias adjustment", "EDU-QWEN-CBAL6-ADJ", "EDU-QWEN-CBAL6-RAW", "Class-balanced chrF++ adjusted minus unadjusted"),
    ("RQ2-SACRE-ADJ-vs-RAW", "RQ2 label-bias adjustment", "EDU-QWEN-SACRE6-ADJ", "EDU-QWEN-SACRE6-RAW", "chrF++ (SacreBLEU) adjusted minus unadjusted"),
    ("RQ2-ALB-QWEN-ADJ-vs-RAW", "RQ2 secondary", "ALB-QWEN-CHRF6-ADJ-01", "ALB-QWEN-CHRF6-RAW-01", "Qwen AlbAna in-domain adjusted minus unadjusted"),
    ("RQ3-QWEN-vs-XLMR-E2A", "RQ3", "XDOM-QWEN-E2A-01", "XDOM-XLMR-E2A-01", "Qwen minus XLM-RoBERTa, EduSenti to AlbAna"),
    ("RQ3-QWEN-vs-XLMR-A2E", "RQ3", "XDOM-QWEN-A2E-01", "XDOM-XLMR-A2E-01", "Qwen minus XLM-RoBERTa, AlbAna to EduSenti"),
    ("RQ3-QWEN-E2A-ADJ-vs-RAW", "RQ3 secondary", "XDOM-QWEN-E2A-01", "XDOM-QWEN-E2A-RAW-RERUN-01", "Qwen EduSenti-to-AlbAna adjusted minus raw, full rerun"),
    ("RQ3-XLMR-IN-vs-E2A", "RQ3", "ALB-XLMR-FT-01", "XDOM-XLMR-E2A-01", "XLM-RoBERTa AlbAna in-domain minus EduSenti-to-AlbAna"),
    ("RQ3-XLMR-IN-vs-A2E", "RQ3", "EDU-XLMR-FT-01", "XDOM-XLMR-A2E-01", "XLM-RoBERTa EduSenti in-domain minus AlbAna-to-EduSenti"),
    ("RQ3-QWEN-IN-vs-A2E", "RQ3", "EDU-QWEN-STATIC6-ADJ", "XDOM-QWEN-A2E-01", "Qwen EduSenti in-domain minus AlbAna-to-EduSenti"),
    ("RQ3-QWEN-IN-vs-E2A", "RQ3", "ALB-QWEN-CHRF6-ADJ-01", "XDOM-QWEN-E2A-01", "Qwen AlbAna in-domain minus EduSenti-to-AlbAna"),
    ("RQ3-ALB-QWEN-vs-XLMR", "RQ3 contextual", "ALB-QWEN-CHRF6-ADJ-01", "ALB-XLMR-FT-01", "Qwen minus XLM-RoBERTa, AlbAna in-domain"),
)


def derived_seed(identifier: str) -> int:
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()
    return (BOOTSTRAP_SEED + int.from_bytes(digest[:4], "big")) % (2**32)


def read_prediction_rows(experiment: audit.Experiment, library_root: Path) -> dict[str, tuple[str, str]]:
    rows = audit.read_csv(audit.experiment_path(experiment, library_root))
    result: dict[str, tuple[str, str]] = {}
    for row in rows:
        row_id = audit.normalized_id(row[experiment.id_column])
        gold = row[experiment.gold_column].strip().lower()
        predicted = audit.prediction_for_row(experiment, row)
        result[row_id] = (gold, predicted)
    return result


def encode(values: list[str]) -> np.ndarray:
    return np.asarray([LABEL_TO_ID[value] for value in values], dtype=np.int8)


def macro_f1(gold: np.ndarray, predicted: np.ndarray) -> float:
    values = []
    for class_id in range(len(audit.LABELS)):
        tp = np.sum((gold == class_id) & (predicted == class_id))
        fp = np.sum((gold != class_id) & (predicted == class_id))
        fn = np.sum((gold == class_id) & (predicted != class_id))
        denominator = 2 * tp + fp + fn
        values.append((2 * tp / denominator) if denominator else 0.0)
    return float(np.mean(values))


def bootstrap_metric_arrays(
    gold: np.ndarray,
    predictions: list[np.ndarray],
    resamples: int,
    seed: int,
) -> list[np.ndarray]:
    """Return stratified-bootstrap macro-F1 arrays for aligned predictions."""
    rng = np.random.default_rng(seed)
    confusion = [np.zeros((resamples, len(audit.LABELS), len(audit.LABELS)), dtype=np.int32) for _ in predictions]

    for true_class in range(len(audit.LABELS)):
        indices = np.flatnonzero(gold == true_class)
        sampled_positions = rng.integers(0, len(indices), size=(resamples, len(indices)))
        for pred_index, predicted in enumerate(predictions):
            sampled_predictions = predicted[indices][sampled_positions]
            for predicted_class in range(len(audit.LABELS)):
                confusion[pred_index][:, true_class, predicted_class] = np.sum(
                    sampled_predictions == predicted_class,
                    axis=1,
                )

    bootstrap_scores: list[np.ndarray] = []
    for matrix in confusion:
        f1_values = []
        for class_id in range(len(audit.LABELS)):
            tp = matrix[:, class_id, class_id]
            fp = matrix[:, :, class_id].sum(axis=1) - tp
            fn = matrix[:, class_id, :].sum(axis=1) - tp
            denominator = 2 * tp + fp + fn
            f1_values.append(np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0))
        bootstrap_scores.append(np.mean(np.stack(f1_values, axis=1), axis=1))
    return bootstrap_scores


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_library_root_argument(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    args = parser.parse_args()
    library_root = resolve_library_root(parser, args.library_root)

    experiments = {experiment.experiment_id: experiment for experiment in audit.EXPERIMENTS}
    prediction_maps = {
        experiment_id: read_prediction_rows(experiment, library_root)
        for experiment_id, experiment in experiments.items()
    }

    uncertainty_rows: list[dict[str, object]] = []
    for experiment_id, experiment in experiments.items():
        mapping = prediction_maps[experiment_id]
        ordered_ids = sorted(mapping, key=lambda value: int(value) if value.isdigit() else value)
        gold = encode([mapping[row_id][0] for row_id in ordered_ids])
        predicted = encode([mapping[row_id][1] for row_id in ordered_ids])
        bootstrap = bootstrap_metric_arrays(
            gold,
            [predicted],
            args.resamples,
            derived_seed(f"uncertainty:{experiment_id}"),
        )[0]
        low, high = interval(bootstrap)
        uncertainty_rows.append({
            "experiment_id": experiment_id,
            "rq": experiment.rq,
            "dataset_direction": experiment.dataset_direction,
            "reporting_status": experiment.reporting_status,
            "n": len(gold),
            "macro_f1": macro_f1(gold, predicted),
            "macro_f1_ci_low": low,
            "macro_f1_ci_high": high,
            "confidence_level": 0.95,
            "bootstrap_resamples": args.resamples,
            "bootstrap_method": "gold-label-stratified percentile",
            "bootstrap_seed": derived_seed(f"uncertainty:{experiment_id}"),
        })

    paired_rows: list[dict[str, object]] = []
    for comparison_id, rq, first_id, second_id, description in PAIRED_COMPARISONS:
        first = prediction_maps[first_id]
        second = prediction_maps[second_id]
        if set(first) != set(second):
            raise ValueError(f"Paired comparison {comparison_id} has different row IDs")
        ordered_ids = sorted(first, key=lambda value: int(value) if value.isdigit() else value)
        first_gold = [first[row_id][0] for row_id in ordered_ids]
        second_gold = [second[row_id][0] for row_id in ordered_ids]
        if first_gold != second_gold:
            raise ValueError(f"Paired comparison {comparison_id} has different gold labels")
        gold = encode(first_gold)
        first_predictions = encode([first[row_id][1] for row_id in ordered_ids])
        second_predictions = encode([second[row_id][1] for row_id in ordered_ids])
        first_bootstrap, second_bootstrap = bootstrap_metric_arrays(
            gold,
            [first_predictions, second_predictions],
            args.resamples,
            derived_seed(f"paired:{comparison_id}"),
        )
        differences = first_bootstrap - second_bootstrap
        low, high = interval(differences)
        first_point = macro_f1(gold, first_predictions)
        second_point = macro_f1(gold, second_predictions)
        paired_rows.append({
            "comparison_id": comparison_id,
            "rq": rq,
            "description": description,
            "first_experiment_id": first_id,
            "second_experiment_id": second_id,
            "n": len(gold),
            "first_macro_f1": first_point,
            "second_macro_f1": second_point,
            "macro_f1_difference": first_point - second_point,
            "difference_ci_low": low,
            "difference_ci_high": high,
            "bootstrap_fraction_difference_gt_zero": float(np.mean(differences > 0)),
            "ci_excludes_zero": str(low > 0 or high < 0).lower(),
            "confidence_level": 0.95,
            "bootstrap_resamples": args.resamples,
            "bootstrap_method": "paired gold-label-stratified percentile",
            "bootstrap_seed": derived_seed(f"paired:{comparison_id}"),
        })

    albana_target = audit.read_csv(library_root / "new corpus/AlbAna_test_10_random.csv")
    agreement_by_id = {
        audit.normalized_id(row["id"]): row["annotation_agreement"].strip().lower()
        for row in albana_target
    }
    agreement_experiments = (
        "ALB-XLMR-FT-01",
        "ALB-QWEN-CHRF6-ADJ-01",
        "XDOM-XLMR-E2A-01",
        "XDOM-QWEN-E2A-01",
    )
    subgroup_rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    for experiment_id in agreement_experiments:
        mapping = prediction_maps[experiment_id]
        subgroup_bootstrap: dict[str, np.ndarray] = {}
        subgroup_points: dict[str, float] = {}
        subgroup_counts: dict[str, int] = {}
        for agreement_group in ("unanimous", "majority"):
            ids = sorted(
                [row_id for row_id in mapping if agreement_by_id[row_id] == agreement_group],
                key=lambda value: int(value) if value.isdigit() else value,
            )
            gold = encode([mapping[row_id][0] for row_id in ids])
            predicted = encode([mapping[row_id][1] for row_id in ids])
            bootstrap = bootstrap_metric_arrays(
                gold,
                [predicted],
                args.resamples,
                derived_seed(f"agreement:{experiment_id}:{agreement_group}"),
            )[0]
            low, high = interval(bootstrap)
            metrics = audit.calculate_metrics(
                [mapping[row_id][0] for row_id in ids],
                [mapping[row_id][1] for row_id in ids],
            )
            subgroup_bootstrap[agreement_group] = bootstrap
            subgroup_points[agreement_group] = metrics["macro_f1"]
            subgroup_counts[agreement_group] = len(ids)
            subgroup_rows.append({
                "experiment_id": experiment_id,
                "dataset_direction": experiments[experiment_id].dataset_direction,
                "agreement_group": agreement_group,
                "n": len(ids),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_ci_low": low,
                "macro_f1_ci_high": high,
                "weighted_f1": metrics["weighted_f1"],
                "positive_f1": metrics["positive_f1"],
                "negative_f1": metrics["negative_f1"],
                "neutral_f1": metrics["neutral_f1"],
                "confidence_level": 0.95,
                "bootstrap_resamples": args.resamples,
                "bootstrap_method": "within-group gold-label-stratified percentile",
                "bootstrap_seed": derived_seed(f"agreement:{experiment_id}:{agreement_group}"),
            })

        # The agreement groups are disjoint, so use independent deterministic
        # resamples and subtract the resulting bootstrap distributions.
        differences = subgroup_bootstrap["unanimous"] - subgroup_bootstrap["majority"]
        low, high = interval(differences)
        difference_rows.append({
            "experiment_id": experiment_id,
            "dataset_direction": experiments[experiment_id].dataset_direction,
            "unanimous_n": subgroup_counts["unanimous"],
            "majority_n": subgroup_counts["majority"],
            "unanimous_macro_f1": subgroup_points["unanimous"],
            "majority_macro_f1": subgroup_points["majority"],
            "macro_f1_difference_unanimous_minus_majority": subgroup_points["unanimous"] - subgroup_points["majority"],
            "difference_ci_low": low,
            "difference_ci_high": high,
            "bootstrap_fraction_difference_gt_zero": float(np.mean(differences > 0)),
            "ci_excludes_zero": str(low > 0 or high < 0).lower(),
            "confidence_level": 0.95,
            "bootstrap_resamples": args.resamples,
            "bootstrap_method": "independent within-group gold-label-stratified percentile",
        })

    write_csv(args.output_dir / "EXPERIMENT_UNCERTAINTY.csv", uncertainty_rows)
    write_csv(args.output_dir / "PAIRED_COMPARISONS.csv", paired_rows)
    write_csv(args.output_dir / "ALBANA_AGREEMENT_ANALYSIS.csv", subgroup_rows)
    write_csv(args.output_dir / "ALBANA_AGREEMENT_DIFFERENCES.csv", difference_rows)
    print(
        f"Wrote {len(uncertainty_rows)} uncertainty rows, {len(paired_rows)} paired comparisons, "
        f"{len(subgroup_rows)} agreement subgroup rows, and {len(difference_rows)} agreement differences."
    )


if __name__ == "__main__":
    main()
