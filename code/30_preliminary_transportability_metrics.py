"""Compute preliminary, descriptive transportability metrics from existing paired outputs.

This script does not fit a model, choose a new threshold for the manuscript, or alter
the formal analysis. It is an internal feasibility check for the proposed metrics.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "04_reports" / "pneumoniamnist_paired_shift_analysis.csv"
OUT = ROOT / "04_reports" / "transportability_preliminary"
OUT.mkdir(parents=True, exist_ok=True)


def as_float(value: str) -> float:
    return float(value)


def load_rows() -> list[dict[str, object]]:
    with INPUT.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    rows = [
        row
        for row in rows
        if row["mapping_status"] == "confirmed_match"
        and row["internal_split"] == "test"
        and row["comparison"] == "PneumoniaMNIST_28x28"
    ]
    if not rows:
        raise RuntimeError("No confirmed internal-test paired rows found")
    return rows


def balanced_accuracy(labels: list[int], predictions: list[int]) -> float:
    positives = [i for i, label in enumerate(labels) if label == 1]
    negatives = [i for i, label in enumerate(labels) if label == 0]
    sensitivity = sum(predictions[i] == 1 for i in positives) / len(positives)
    specificity = sum(predictions[i] == 0 for i in negatives) / len(negatives)
    return (sensitivity + specificity) / 2.0


def threshold_metrics(rows: list[dict[str, object]], threshold: float) -> dict[str, float]:
    labels = [int(row["true_label"]) for row in rows]
    original = [as_float(str(row["original_probability"])) for row in rows]
    transformed = [as_float(str(row["transformed_probability"])) for row in rows]
    source_pred = [int(score >= threshold) for score in original]
    shifted_pred = [int(score >= threshold) for score in transformed]
    source_ba = balanced_accuracy(labels, source_pred)
    shifted_ba = balanced_accuracy(labels, shifted_pred)

    normal = [i for i, label in enumerate(labels) if label == 0]
    pneumonia = [i for i, label in enumerate(labels) if label == 1]
    source_correct_normal = [i for i in normal if source_pred[i] == 0]
    source_correct_pneumonia = [i for i in pneumonia if source_pred[i] == 1]
    harmful_normal = [i for i in source_correct_normal if shifted_pred[i] == 1]
    harmful_pneumonia = [i for i in source_correct_pneumonia if shifted_pred[i] == 0]

    return {
        "n": float(len(rows)),
        "n_groups": float(len({str(row["patient_id"]) for row in rows})),
        "threshold": threshold,
        "source_balanced_accuracy": source_ba,
        "shifted_balanced_accuracy": shifted_ba,
        "balanced_accuracy_drop": source_ba - shifted_ba,
        "source_specificity": sum(source_pred[i] == 0 for i in normal) / len(normal),
        "shifted_specificity": sum(shifted_pred[i] == 0 for i in normal) / len(normal),
        "source_sensitivity": sum(source_pred[i] == 1 for i in pneumonia) / len(pneumonia),
        "shifted_sensitivity": sum(shifted_pred[i] == 1 for i in pneumonia) / len(pneumonia),
        "hcr_normal": len(harmful_normal) / len(source_correct_normal),
        "hcr_pneumonia": len(harmful_pneumonia) / len(source_correct_pneumonia),
        "harmful_crossings_normal": float(len(harmful_normal)),
        "harmful_crossings_pneumonia": float(len(harmful_pneumonia)),
        "source_correct_normal": float(len(source_correct_normal)),
        "source_correct_pneumonia": float(len(source_correct_pneumonia)),
        "all_prediction_flip_rate": sum(source_pred[i] != shifted_pred[i] for i in range(len(rows))) / len(rows),
    }


def target_oracle(rows: list[dict[str, object]]) -> tuple[float, float]:
    scores = sorted({as_float(str(row["transformed_probability"])) for row in rows})
    candidates = [0.0] + scores + [1.0]
    best_threshold = candidates[0]
    best_ba = -1.0
    labels = [int(row["true_label"]) for row in rows]
    transformed = [as_float(str(row["transformed_probability"])) for row in rows]
    for threshold in candidates:
        ba = balanced_accuracy(labels, [int(score >= threshold) for score in transformed])
        if ba > best_ba or (math.isclose(ba, best_ba) and threshold < best_threshold):
            best_threshold = threshold
            best_ba = ba
    return best_threshold, best_ba


def bootstrap(rows: list[dict[str, object]], threshold: float, seed: int = 20260822, n: int = 2000) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["patient_id"])].append(row)
    group_rows = list(groups.values())
    rng = random.Random(seed)
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(n):
        sample = [row for _ in range(len(group_rows)) for row in rng.choice(group_rows)]
        metrics = threshold_metrics(sample, threshold)
        for key in ("balanced_accuracy_drop", "hcr_normal", "hcr_pneumonia", "shifted_specificity", "shifted_sensitivity"):
            values[key].append(metrics[key])

    result = {}
    for key, series in values.items():
        series.sort()
        result[key] = {
            "mean": sum(series) / len(series),
            "ci_low": series[int(0.025 * len(series))],
            "ci_high": series[int(0.975 * len(series)) - 1],
            "n_bootstrap": float(len(series)),
        }
    return result


def write_csv(records: list[dict[str, object]], path: Path) -> None:
    fields = list(records[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    all_rows = load_rows()
    records = []
    bootstrap_records = {}
    for model in sorted({str(row["model"]) for row in all_rows}):
        rows = [row for row in all_rows if str(row["model"]) == model]
        threshold = as_float(str(rows[0]["internal_validation_threshold"]))
        metrics = threshold_metrics(rows, threshold)
        oracle_threshold, oracle_ba = target_oracle(rows)
        metrics.update(
            {
                "model": model,
                "target_oracle_threshold_descriptive_only": oracle_threshold,
                "target_oracle_balanced_accuracy_descriptive_only": oracle_ba,
                "threshold_rescue_gap_descriptive_only": oracle_ba - metrics["shifted_balanced_accuracy"],
            }
        )
        records.append(metrics)
        bootstrap_records[model] = bootstrap(rows, threshold)

    write_csv(records, OUT / "preliminary_transportability_metrics.csv")
    (OUT / "preliminary_transportability_bootstrap.json").write_text(
        json.dumps(bootstrap_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Preliminary transportability metrics",
        "",
        "This is a descriptive feasibility analysis computed from the existing 108 confirmed internal-test paired images.",
        "No model was retrained and no new threshold was used in the formal manuscript results.",
        "The target-oracle threshold and rescue gap are exploratory because they use the transformed labels directly.",
        "",
        "## Definitions",
        "",
        "- HCR_normal: among source-correct NORMAL images, the proportion crossing from below to above the frozen threshold.",
        "- HCR_pneumonia: among source-correct PNEUMONIA images, the proportion crossing from above to below the frozen threshold.",
        "- Threshold rescue gap: descriptive target-optimal balanced accuracy minus frozen-threshold balanced accuracy.",
        "",
        "## Results",
        "",
    ]
    for record in records:
        lines.extend(
            [
                f"### {record['model']}",
                "",
                f"Frozen threshold: {record['threshold']:.3f}; n={int(record['n'])}; groups={int(record['n_groups'])}.",
                f"Balanced accuracy changed from {record['source_balanced_accuracy']:.4f} to {record['shifted_balanced_accuracy']:.4f}; drop={record['balanced_accuracy_drop']:.4f}.",
                f"HCR_normal={record['hcr_normal']:.4f} ({int(record['harmful_crossings_normal'])}/{int(record['source_correct_normal'])}); HCR_pneumonia={record['hcr_pneumonia']:.4f} ({int(record['harmful_crossings_pneumonia'])}/{int(record['source_correct_pneumonia'])}).",
                f"Descriptive target-oracle threshold={record['target_oracle_threshold_descriptive_only']:.6f}; target-oracle balanced accuracy={record['target_oracle_balanced_accuracy_descriptive_only']:.4f}; rescue gap={record['threshold_rescue_gap_descriptive_only']:.4f}.",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "The existing paired data support a class-conditional threshold-failure metric, but not yet a general transportability claim.",
            "The next experiment should repeat this analysis over a prespecified resolution/interpolation/geometry grid and across additional architectures before naming the metric as a manuscript contribution.",
        ]
    )
    (OUT / "README_preliminary_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "preliminary_transportability_metrics.csv")
    print(OUT / "preliminary_transportability_bootstrap.json")
    print(OUT / "README_preliminary_metrics.md")


if __name__ == "__main__":
    main()
