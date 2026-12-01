#!/usr/bin/env python3
"""Measure sensitivity to the exact EduSenti training--test overlap."""

from __future__ import annotations

import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path

import audit_experiments as audit
from repository_paths import add_library_root_argument, resolve_library_root


def normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def read_ids(path: Path) -> list[int]:
    return [int(value) for value in path.read_text().split()]


def main() -> None:
    parser = argparse.ArgumentParser()
    add_library_root_argument(parser)
    parser.add_argument("--output", type=Path, default=Path("docs/EDUSENTI_DUPLICATE_SENSITIVITY.csv"))
    args = parser.parse_args()
    library_root = resolve_library_root(parser, args.library_root)

    data = audit.read_csv(library_root / "edusenti-corpus/sq.csv")
    train_ids = read_ids(library_root / "edusenti-corpus/train.txt")
    test_ids = read_ids(library_root / "edusenti-corpus/test.txt")

    train_by_text: dict[str, list[int]] = defaultdict(list)
    test_by_text: dict[str, list[int]] = defaultdict(list)
    for row_id in train_ids:
        train_by_text[normalize_text(data[row_id]["text"])].append(row_id)
    for row_id in test_ids:
        test_by_text[normalize_text(data[row_id]["text"])].append(row_id)
    overlaps = sorted(set(train_by_text) & set(test_by_text))
    if len(overlaps) != 1:
        raise ValueError(f"Expected one EduSenti training--test overlap, found {len(overlaps)}")

    overlap_text = overlaps[0]
    train_row_id = train_by_text[overlap_text][0]
    test_row_id = test_by_text[overlap_text][0]
    if data[train_row_id]["label"] != data[test_row_id]["label"]:
        raise ValueError("The overlapping rows have different gold labels")

    output_rows: list[dict[str, object]] = []
    for experiment in audit.EXPERIMENTS:
        if experiment.target != "edusenti":
            continue
        predictions = audit.read_csv(library_root / experiment.relative_path)
        gold_all: list[str] = []
        predicted_all: list[str] = []
        gold_without: list[str] = []
        predicted_without: list[str] = []
        duplicate_gold = ""
        duplicate_prediction = ""
        retrieved_duplicate = "not_applicable"
        retrieval_rank: int | str = "not_applicable"

        for row in predictions:
            row_id = audit.normalized_id(row[experiment.id_column])
            gold = row[experiment.gold_column].strip().lower()
            predicted = audit.prediction_for_row(experiment, row)
            gold_all.append(gold)
            predicted_all.append(predicted)
            if row_id == str(test_row_id):
                duplicate_gold = gold
                duplicate_prediction = predicted
                if experiment.dataset_direction == "EduSenti in-domain" and "retrieved_row_ids" in row:
                    retrieved_ids = [int(value) for value in ast.literal_eval(row["retrieved_row_ids"])]
                    retrieved_duplicate = str(train_row_id in retrieved_ids).lower()
                    retrieval_rank = retrieved_ids.index(train_row_id) + 1 if train_row_id in retrieved_ids else "not_retrieved"
            else:
                gold_without.append(gold)
                predicted_without.append(predicted)

        if not duplicate_gold:
            raise ValueError(f"Missing overlapping test row in {experiment.experiment_id}")
        full_metrics = audit.calculate_metrics(gold_all, predicted_all)
        without_metrics = audit.calculate_metrics(gold_without, predicted_without)
        output_rows.append({
            "experiment_id": experiment.experiment_id,
            "rq": experiment.rq,
            "dataset_direction": experiment.dataset_direction,
            "reporting_status": experiment.reporting_status,
            "overlap_train_row_id": train_row_id,
            "overlap_test_row_id": test_row_id,
            "same_gold_label": "true",
            "duplicate_test_prediction": duplicate_prediction,
            "duplicate_test_correct": str(duplicate_prediction == duplicate_gold).lower(),
            "duplicate_train_row_used_as_context": retrieved_duplicate,
            "duplicate_context_rank": retrieval_rank,
            "full_test_n": len(gold_all),
            "full_test_macro_f1": full_metrics["macro_f1"],
            "sensitivity_test_n": len(gold_without),
            "macro_f1_without_duplicate_test_row": without_metrics["macro_f1"],
            "macro_f1_change_without_minus_full": without_metrics["macro_f1"] - full_metrics["macro_f1"],
            "source_prediction_file": experiment.relative_path,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(audit.stable_csv_row(row) for row in output_rows)
    print(
        f"Found overlap train row {train_row_id} / test row {test_row_id}; "
        f"wrote {len(output_rows)} sensitivity rows to {args.output}."
    )


if __name__ == "__main__":
    main()
