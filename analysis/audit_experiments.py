#!/usr/bin/env python3
"""Recompute and align the thesis experiment results without copying raw data.

The script reads retained prediction and dataset files stored separately from
the repository. It writes only aggregate metrics and hashes to the thesis
repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from repository_paths import add_library_root_argument, resolve_library_root


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("positive", "negative", "neutral")
EDUSENTI_LABELS = {"+": "positive", "-": "negative", "n": "neutral"}
ALBANA_LABELS = {"0": "neutral", "1": "positive", "2": "negative"}
CSV_FLOAT_DECIMAL_PLACES = 12


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    rq: str
    dataset_direction: str
    model_setting: str
    relative_path: str
    target: str
    id_column: str
    gold_column: str
    prediction_column: str | None
    selection_status: str
    reporting_status: str
    score_argmax: bool = False
    score_biases: tuple[float, float, float] | None = None
    source_scope: str = "library"


EXPERIMENTS = (
    Experiment(
        "EDU-XLMR-FT-01", "RQ1", "EduSenti in-domain",
        "XLM-RoBERTa-base fine-tuning",
        "OriginalXLM roberta/xlmr_base_edusenti_test_predictions.csv",
        "edusenti", "row_id", "gold_sentiment", "pred_sentiment",
        "best checkpoint selected by validation weighted F1; early stopping", "main",
    ),
    Experiment(
        "EDU-LABSE-SVM-01", "RQ1", "EduSenti in-domain",
        "LaBSE frozen embeddings plus linear SVM",
        "LaBSE/labse_test_predictions.csv",
        "edusenti", "row_id", "label_name", "svm_pred_label",
        "SVM outperformed logistic regression on validation", "main",
    ),
    Experiment(
        "EDU-LABSE-FT-01", "RQ1", "EduSenti in-domain",
        "LaBSE end-to-end sequence classification",
        "EDU-LABSE-FT-01/labse_finetuned_test_predictions.csv",
        "edusenti", "row_id", "true_label", "pred_label",
        "best checkpoint selected by validation weighted F1; early stopping; reproducibility rerun retained to recover row-level predictions", "secondary audited rerun",
    ),
    Experiment(
        "EDU-E5-FT-01", "RQ1", "EduSenti in-domain",
        "multilingual-E5 sequence classification",
        "multilingual-e5-base(SequenceClassification)/standard_multilingual_e5_sequence_classification_test_predictions.csv",
        "edusenti", "row_id", "true_label", "pred_label",
        "best checkpoint selected by validation weighted F1", "secondary",
    ),
    Experiment(
        "EDU-QWEN-STATIC6-RAW", "RQ2", "EduSenti in-domain",
        "Qwen3-8B static balanced six-shot, no label-bias adjustment",
        "EDU-QWEN-STATIC6-EXPANDED-01/EDU_QWEN_STATIC6_recovery_bundle/EDU_QWEN_STATIC6_test_predictions_expanded_bias.csv",
        "edusenti", "row_id", "label_name", None,
        "fixed demonstrations; derived from retained raw scores; expanded validation search does not affect raw predictions", "main controlled comparison",
        score_argmax=True,
    ),
    Experiment(
        "EDU-QWEN-STATIC6-ADJ", "RQ1/RQ2", "EduSenti in-domain",
        "Qwen3-8B static balanced six-shot, additive label-bias adjustment tuned on the validation set",
        "EDU-QWEN-STATIC6-EXPANDED-01/EDU_QWEN_STATIC6_recovery_bundle/EDU_QWEN_STATIC6_test_predictions_expanded_bias.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "fixed demonstrations; adjustment selected on validation by a step-0.25 search; unique stable interior optimum (0, -7.0, -9.25) at limits 12 and 20", "main generative baseline",
    ),
    Experiment(
        "EDU-QWEN-CHRFP6-RAW", "RQ2", "EduSenti in-domain",
        "Qwen3-8B custom chrF++ top-six retrieval, no label-bias adjustment",
        "Qwen3-8B(chef)/qwen3_8b_chrfpp_top6_calibrated_predictions.csv",
        "edusenti", "row_id", "label_name", None,
        "demonstrations retrieved from training under a fixed retrieval procedure; derived from stored raw scores", "RQ2 demonstration-selection comparison",
        score_argmax=True,
    ),
    Experiment(
        "EDU-QWEN-CHRFP6-ADJ", "RQ2", "EduSenti in-domain",
        "Qwen3-8B custom chrF++ top-six retrieval, additive label-bias adjustment tuned on the validation set",
        "Qwen3-8B(chef)/qwen3_8b_chrfpp_top6_calibrated_predictions.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "demonstrations retrieved from training; adjustment values selected on validation", "RQ2 complete prediction-setting comparison",
    ),
    Experiment(
        "EDU-QWEN-CBAL6-RAW", "RQ2", "EduSenti in-domain",
        "Qwen3-8B class-balanced chrF++ six-shot retrieval, no label-bias adjustment",
        "Qwen3-8B(chef)/qwen3_8b_chrfpp_class_balanced_calibrated_predictions.csv",
        "edusenti", "row_id", "label_name", None,
        "demonstrations retrieved from training under a fixed retrieval procedure; derived from stored raw scores", "RQ2 demonstration-selection comparison",
        score_argmax=True,
    ),
    Experiment(
        "EDU-QWEN-CBAL6-ADJ", "RQ2", "EduSenti in-domain",
        "Qwen3-8B class-balanced chrF++ six-shot retrieval, additive label-bias adjustment tuned on the validation set",
        "Qwen3-8B(chef)/qwen3_8b_chrfpp_class_balanced_calibrated_predictions.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "demonstrations retrieved from training; adjustment values selected on validation", "RQ2 complete prediction-setting comparison",
    ),
    Experiment(
        "EDU-QWEN-SACRE6-RAW", "RQ2", "EduSenti in-domain",
        "Qwen3-8B chrF++ top-six retrieval (SacreBLEU), no label-bias adjustment",
        "Qwen3-8bchrf_wordorder2/qwen3_8b_sacrebleu_chrf_word_order2_top6_predictions.csv",
        "edusenti", "row_id", "label_name", None,
        "demonstrations retrieved from training under a fixed retrieval procedure; derived from stored raw scores", "RQ2 demonstration-selection comparison",
        score_argmax=True,
    ),
    Experiment(
        "EDU-QWEN-SACRE6-ADJ", "RQ2", "EduSenti in-domain",
        "Qwen3-8B chrF++ top-six retrieval (SacreBLEU), additive label-bias adjustment tuned on the validation set",
        "Qwen3-8bchrf_wordorder2/qwen3_8b_sacrebleu_chrf_word_order2_top6_predictions.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "demonstrations retrieved from training; adjustment values selected on validation", "RQ2 complete prediction-setting comparison",
    ),
    Experiment(
        "EDU-GEMMA-LF9-01", "RQ1", "EduSenti in-domain",
        "Gemma-3-4B-IT label-first, chrF++ nine-shot retrieval (SacreBLEU)",
        "Gemma3_4b/gemma3_4b_it_best_sacrebleu_label_first_shot_ablation_sacrebleu_chrf_word_order2_top9_label_first_predictions_with_confidence.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "validation-best within a post-hoc prompt/shot grid", "exploratory",
    ),
    Experiment(
        "EDU-EUROLLM-CHRF3-01", "RQ1", "EduSenti in-domain",
        "EuroLLM-9B-Instruct, chrF++ top-three retrieval (SacreBLEU)",
        "EuroLLM/eurollm_9b_instruct_chrf_topk_overall_3shot_predictions.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "validation-best shot count inside a test-adaptive retrieval search", "exploratory",
    ),
    Experiment(
        "EDU-APERTUS-CUSTOM6-01", "RQ1", "EduSenti in-domain",
        "Apertus-8B-Instruct custom class-balanced chrF++ six-shot retrieval",
        "Apertus Working/apertus_8b_custom_chrfpp_class_balanced_6shot_6shot_abc_predictions.csv",
        "edusenti", "row_id", "label_name", "pred_label",
        "validation-best of two late exploratory retrieval variants", "exploratory",
    ),
    Experiment(
        "ALB-XLMR-FT-01", "RQ1", "AlbAna in-domain",
        "XLM-RoBERTa-base fine-tuning",
        "Xlmr(newdataset)/xlmr_albana_test_predictions.csv",
        "albana", "id", "gold_label", "predicted_label",
        "best checkpoint selected by validation weighted F1; early stopping", "main",
    ),
    Experiment(
        "ALB-QWEN-CHRF6-RAW-01", "RQ2", "AlbAna in-domain",
        "Qwen3-8B chrF++ top-six retrieval (SacreBLEU), no label-bias adjustment",
        "Qwen 3.8B AlbAna indomain/C_albana_indomain_raw_predictions.csv",
        "albana", "row_id", "label_name", None,
        "retrieval protocol fixed before test evaluation; derived from stored raw scores",
        "secondary controlled comparison",
        score_argmax=True,
    ),
    Experiment(
        "ALB-QWEN-CHRF6-ADJ-01", "RQ2/RQ3", "AlbAna in-domain",
        "Qwen3-8B chrF++ top-six retrieval (SacreBLEU), additive label-bias adjustment tuned on the validation set",
        "Qwen 3.8B AlbAna indomain/C_albana_indomain_test_scored.csv",
        "albana", "row_id", "label_name", None,
        "retrieval protocol fixed before test evaluation; expanded validation search selected the unique stable interior optimum (0, 6.75, 7.5) at limits 8, 12, and 20",
        "main RQ3 in-domain reference",
        score_biases=(0.0, 6.75, 7.5),
    ),
    Experiment(
        "XDOM-XLMR-E2A-01", "RQ3", "EduSenti to AlbAna",
        "XLM-RoBERTa-base transfer",
        "XLMR cross dataset/xlmr_edusenti_to_albana_predictions.csv",
        "albana", "id", "gold_sentiment", "pred_sentiment",
        "fixed transfer direction", "main candidate",
    ),
    Experiment(
        "XDOM-XLMR-A2E-01", "RQ3", "AlbAna to EduSenti",
        "XLM-RoBERTa-base transfer",
        "XLMR cross dataset/xlmr_albana_to_edusenti_predictions.csv",
        "edusenti", "row_id", "gold_sentiment", "pred_sentiment",
        "fixed transfer direction", "main candidate",
    ),
    Experiment(
        "XDOM-QWEN-E2A-RAW-RERUN-01", "RQ3 secondary", "EduSenti to AlbAna",
        "Qwen3-8B transfer, no label-bias adjustment",
        "XDOM-QWEN-E2A-A100-FULLRERUN-01/XDOM_QWEN_E2A_A100_full_test_predictions.csv",
        "albana", "row_id", "label_name", None,
        "complete A100/BF16 rerun; source-domain retrieval fixed; raw predictions derived from retained candidate scores",
        "secondary rerun diagnostic",
        score_argmax=True,
        source_scope="project_private",
    ),
    Experiment(
        "XDOM-QWEN-E2A-01", "RQ3", "EduSenti to AlbAna",
        "Qwen3-8B transfer, audited full rerun",
        "XDOM-QWEN-E2A-A100-FULLRERUN-01/XDOM_QWEN_E2A_A100_full_test_predictions.csv",
        "albana", "row_id", "label_name", "pred_label",
        "complete A100/BF16 rerun; historical validation result not reproduced; adjustment selected on source validation from 26 tied optima by minimum squared bias magnitude; stable interior selection (0, 6.0, 0.5) at limits 8, 12, and 20",
        "main audited rerun",
        source_scope="project_private",
    ),
    Experiment(
        "XDOM-QWEN-A2E-01", "RQ3", "AlbAna to EduSenti",
        "Qwen3-8B transfer",
        "Qwen3_8B_cross_dataset/B_albana_to_edusenti_test_scored.csv",
        "edusenti", "row_id", "label_name", None,
        "fixed transfer direction; expanded validation search selected the unique stable interior optimum (0, 6.75, 7.5) at limits 8, 12, and 20",
        "main candidate",
        score_biases=(0.0, 6.75, 7.5),
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def experiment_path(experiment: Experiment, library_root: Path) -> Path:
    if experiment.source_scope == "project_private":
        return PROJECT_ROOT / "private" / "evidence" / experiment.relative_path
    if experiment.source_scope != "library":
        raise ValueError(
            f"unknown source scope for {experiment.experiment_id}: "
            f"{experiment.source_scope}"
        )
    return library_root / experiment.relative_path


def normalized_id(value: str) -> str:
    value = str(value).strip()
    if value.endswith(".0") and value[:-2].isdigit():
        return value[:-2]
    return value


def load_targets(library_root: Path) -> tuple[dict[str, dict[str, dict[str, str]]], dict[str, str]]:
    edu_data_path = library_root / "edusenti-corpus/sq.csv"
    edu_split_path = library_root / "edusenti-corpus/test.txt"
    edu_rows = read_csv(edu_data_path)
    edu_ids = [normalized_id(line) for line in edu_split_path.read_text().splitlines() if line.strip()]
    edu = {
        row_id: {
            "text": edu_rows[int(row_id)]["text"],
            "gold": EDUSENTI_LABELS[edu_rows[int(row_id)]["label"]],
        }
        for row_id in edu_ids
    }

    albana_path = library_root / "new corpus/AlbAna_test_10_random.csv"
    albana_rows = read_csv(albana_path)
    albana = {
        normalized_id(row["id"]): {
            "text": row["text"],
            "gold": ALBANA_LABELS[row["label"]],
        }
        for row in albana_rows
    }

    hashes = {
        "edusenti_data_sha256": sha256(edu_data_path),
        "edusenti_split_sha256": sha256(edu_split_path),
        "albana_test_sha256": sha256(albana_path),
    }
    return {"edusenti": edu, "albana": albana}, hashes


def score_argmax(
    row: dict[str, str],
    biases: tuple[float, float, float] | None = None,
) -> str:
    offsets = biases or (0.0, 0.0, 0.0)
    scores = {
        label: float(row[f"score_{label}"]) + offsets[index]
        for index, label in enumerate(LABELS)
    }
    return max(LABELS, key=lambda label: scores[label])


def prediction_for_row(experiment: Experiment, row: dict[str, str]) -> str:
    if experiment.score_biases is not None:
        return score_argmax(row, experiment.score_biases)
    if experiment.score_argmax:
        return score_argmax(row)
    if experiment.prediction_column is None:
        raise ValueError(
            f"Experiment {experiment.experiment_id} has no prediction rule"
        )
    return row[experiment.prediction_column].strip().lower()


def prediction_rule(experiment: Experiment) -> str:
    if experiment.score_biases is not None:
        values = ",".join(f"{value:g}" for value in experiment.score_biases)
        return f"candidate-score argmax after additive constants ({values})"
    if experiment.score_argmax:
        return "candidate-score argmax without additive constants"
    return f"stored prediction column {experiment.prediction_column}"


def calculate_metrics(gold: list[str], predicted: list[str]) -> dict[str, float]:
    total = len(gold)
    accuracy = sum(g == p for g, p in zip(gold, predicted)) / total
    supports = Counter(gold)
    per_class: dict[str, dict[str, float]] = {}
    for label in LABELS:
        true_positive = sum(g == label and p == label for g, p in zip(gold, predicted))
        false_positive = sum(g != label and p == label for g, p in zip(gold, predicted))
        false_negative = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}

    macro_precision = sum(per_class[label]["precision"] for label in LABELS) / len(LABELS)
    macro_recall = sum(per_class[label]["recall"] for label in LABELS) / len(LABELS)
    macro_f1 = sum(per_class[label]["f1"] for label in LABELS) / len(LABELS)
    weighted_f1 = sum(per_class[label]["f1"] * supports[label] for label in LABELS) / total
    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "positive_f1": per_class["positive"]["f1"],
        "negative_f1": per_class["negative"]["f1"],
        "neutral_f1": per_class["neutral"]["f1"],
    }


def stable_csv_row(row: dict[str, object]) -> dict[str, object]:
    """Round serialized floats so equivalent environments write identical CSVs."""
    return {
        key: round(value, CSV_FLOAT_DECIMAL_PLACES) if isinstance(value, float) else value
        for key, value in row.items()
    }


def audit_experiment(experiment: Experiment, library_root: Path, targets: dict[str, dict[str, dict[str, str]]], hashes: dict[str, str]) -> dict[str, str | int | float]:
    path = experiment_path(experiment, library_root)
    rows = read_csv(path)
    target = targets[experiment.target]

    ids = [normalized_id(row[experiment.id_column]) for row in rows]
    prediction_ids = set(ids)
    target_ids = set(target)
    duplicate_ids = len(ids) - len(prediction_ids)
    missing_ids = len(target_ids - prediction_ids)
    extra_ids = len(prediction_ids - target_ids)

    gold: list[str] = []
    predicted: list[str] = []
    gold_mismatches = 0
    text_mismatches = 0
    invalid_predictions = 0
    for row, row_id in zip(rows, ids):
        row_gold = row[experiment.gold_column].strip().lower()
        row_prediction = prediction_for_row(experiment, row)
        gold.append(row_gold)
        predicted.append(row_prediction)
        if row_id not in target:
            continue
        gold_mismatches += row_gold != target[row_id]["gold"]
        if "text" in row:
            text_mismatches += row["text"] != target[row_id]["text"]
        invalid_predictions += row_prediction not in LABELS

    metrics = calculate_metrics(gold, predicted)
    alignment_ok = not any((duplicate_ids, missing_ids, extra_ids, gold_mismatches, text_mismatches, invalid_predictions))
    target_hash = hashes["albana_test_sha256"] if experiment.target == "albana" else hashes["edusenti_data_sha256"]
    split_hash = "not_applicable" if experiment.target == "albana" else hashes["edusenti_split_sha256"]
    return {
        "experiment_id": experiment.experiment_id,
        "rq": experiment.rq,
        "dataset_direction": experiment.dataset_direction,
        "model_setting": experiment.model_setting,
        "selection_status": experiment.selection_status,
        "reporting_status": experiment.reporting_status,
        "n": len(rows),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "positive_f1": metrics["positive_f1"],
        "negative_f1": metrics["negative_f1"],
        "neutral_f1": metrics["neutral_f1"],
        "alignment_ok": str(alignment_ok).lower(),
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "gold_mismatches": gold_mismatches,
        "text_mismatches": text_mismatches,
        "invalid_predictions": invalid_predictions,
        "prediction_sha256": sha256(path),
        "target_data_sha256": target_hash,
        "target_split_sha256": split_hash,
        "source_prediction_file": (
            f"private/evidence/{experiment.relative_path}"
            if experiment.source_scope == "project_private"
            else experiment.relative_path
        ),
        "prediction_derivation": prediction_rule(experiment),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_library_root_argument(parser)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/EXPERIMENT_AUDIT.csv"),
        help="Aggregate CSV to write; no texts or row-level predictions are copied.",
    )
    args = parser.parse_args()
    library_root = resolve_library_root(parser, args.library_root)

    targets, hashes = load_targets(library_root)
    audited = [audit_experiment(experiment, library_root, targets, hashes) for experiment in EXPERIMENTS]
    if not all(row["alignment_ok"] == "true" for row in audited):
        raise SystemExit("Alignment audit failed; output was not written.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows(stable_csv_row(row) for row in audited)

    print(f"Wrote {len(audited)} verified aggregate rows to {args.output}")


if __name__ == "__main__":
    main()
