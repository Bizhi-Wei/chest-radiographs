"""RSNA age stratification and oracle-threshold bootstrap variability (post-v14).

Two descriptive robustness analyses on the cached per-image probabilities of
the four frozen checkpoints (script 45 cache; no retraining, no re-inference):

1. Age stratification: the evaluation cohort is predominantly adult but
   includes a pediatric-age minority (patients younger than 18). Frozen-model
   frozen-threshold metrics are reported separately for the pediatric-age
   (<18 years) and adult (>=18 years) subgroups with patient-level bootstrap
   intervals, testing whether domain match by age moderates the
   operating-point failure.
2. Oracle-threshold variability: the descriptive oracle thresholds of
   script 45 are point estimates. Here the oracle threshold (specificity
   >= 0.90 with maximal sensitivity) and the Youden-optimal threshold are
   recomputed on each of 1,000 patient-level bootstrap resamples of the full
   cohort, and the distribution width of the "right" threshold is reported.
   Oracle thresholds remain descriptive and feed no formal metric.

Intervals use 1,000 patient-level percentile bootstrap resamples (seed
20260805), consistent with the internal and RSNA evaluation protocols.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
COHORT_CSV = ROOT / "04_reports/rsna_independent_domain_shift_20260823/cohort_selection.csv"
PRED_CACHE = ROOT / "04_reports/rsna_operating_point_recovery_20260824/predictions.csv"
OUT_DIR = ROOT / "04_reports/rsna_age_oracle_robustness_20260824"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000
AGE_CUT = 18

MODEL_THRESHOLDS = {
    "ResNet18-pediatric": 0.450,
    "MobileNetV3-Small-pediatric": 0.345,
    "ResNet18-multires-full": 0.195,
    "MobileNetV3-Small-multires-full": 0.160,
}


def ece(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    value = 0.0
    for i in range(bins):
        mask = (probs >= edges[i]) & ((probs <= edges[i + 1]) if i == bins - 1 else (probs < edges[i + 1]))
        if mask.any():
            value += float(mask.mean()) * abs(float(labels[mask].mean()) - probs[mask].mean())
    return value


def metric_set(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = probs >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return {
        "n": int(len(labels)), "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(labels, probs)), "pr_auc": float(average_precision_score(labels, probs)),
        "balanced_accuracy": float((sens + spec) / 2), "sensitivity": float(sens), "specificity": float(spec),
        "ppv": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "brier": float(brier_score_loss(labels, probs)), "ece": float(ece(labels, probs)),
        "predicted_positive_rate": float(pred.mean()),
    }


def bootstrap_metric_ci(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, threshold: float,
                        metrics: tuple[str, ...] = ("roc_auc", "sensitivity", "specificity")) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    unique = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    values: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(BOOTSTRAP_SAMPLES):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_group[g] for g in sampled])
        row = metric_set(labels[idx], probs[idx], threshold)
        for m in metrics:
            values[m].append(row[m])
    return {m: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for m, v in values.items()}


def oracle_thresholds(labels: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(labels, probs)
    ok = np.flatnonzero((1 - fpr) >= 0.90)
    spec90 = float(thresholds[ok[np.argmax(tpr[ok])]])
    youden = float(thresholds[int(np.argmax(tpr - fpr))])
    return spec90, youden


def age_stratified_analysis(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels_all = cohort["label"].to_numpy(dtype=int)
    groups_all = cohort["patient_id"].to_numpy()
    cohort = cohort.assign(age_group=np.where(cohort["age"] < AGE_CUT, f"<{AGE_CUT}", f">={AGE_CUT}"))
    for age_group in (f"<{AGE_CUT}", f">={AGE_CUT}"):
        mask = cohort["age_group"].eq(age_group).to_numpy()
        labels, groups = labels_all[mask], groups_all[mask]
        for model, threshold in MODEL_THRESHOLDS.items():
            probs = preds[model].to_numpy()[mask]
            metrics = metric_set(labels, probs, threshold)
            ci = bootstrap_metric_ci(labels, probs, groups, threshold)
            rows.append({
                "model": model, "age_group": age_group,
                "patients": int(np.unique(groups).size), "prevalence": round(float(labels.mean()), 4),
                **{k: round(v, 4) for k, v in metrics.items()},
                **{f"{m}_ci_{side}": round(ci[m][0 if side == "low" else 1], 4)
                   for m in ci for side in ("low", "high")},
            })
        print(f"  age {age_group}: n={mask.sum()} ({np.unique(groups).size} patients) done", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "age_stratified_metrics.csv", index=False)
    return frame


def oracle_bootstrap_analysis(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    labels = cohort["label"].to_numpy(dtype=int)
    groups = cohort["patient_id"].to_numpy()
    unique = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled_groups = [rng.choice(unique, size=len(unique), replace=True) for _ in range(BOOTSTRAP_SAMPLES)]
    rows = []
    for model, frozen in MODEL_THRESHOLDS.items():
        probs = preds[model].to_numpy()
        point90, point_youden = oracle_thresholds(labels, probs)
        boot90, boot_youden = [], []
        for sampled in sampled_groups:
            idx = np.concatenate([index_by_group[g] for g in sampled])
            s90, sy = oracle_thresholds(labels[idx], probs[idx])
            boot90.append(s90)
            boot_youden.append(sy)
        rows.append({
            "model": model, "frozen_threshold": frozen,
            "oracle_spec90_threshold_point": round(point90, 4),
            "oracle_spec90_threshold_median": round(float(np.median(boot90)), 4),
            "oracle_spec90_threshold_ci_low": round(float(np.percentile(boot90, 2.5)), 4),
            "oracle_spec90_threshold_ci_high": round(float(np.percentile(boot90, 97.5)), 4),
            "youden_threshold_point": round(point_youden, 4),
            "youden_threshold_median": round(float(np.median(boot_youden)), 4),
            "youden_threshold_ci_low": round(float(np.percentile(boot_youden, 2.5)), 4),
            "youden_threshold_ci_high": round(float(np.percentile(boot_youden, 97.5)), 4),
        })
        print(f"  {model}: oracle spec0.90 median {rows[-1]['oracle_spec90_threshold_median']} "
              f"({rows[-1]['oracle_spec90_threshold_ci_low']}-{rows[-1]['oracle_spec90_threshold_ci_high']}), "
              f"youden median {rows[-1]['youden_threshold_median']} "
              f"({rows[-1]['youden_threshold_ci_low']}-{rows[-1]['youden_threshold_ci_high']})", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "oracle_threshold_bootstrap.csv", index=False)
    return frame


def main() -> None:
    cohort = pd.read_csv(COHORT_CSV)
    preds = pd.read_csv(PRED_CACHE)
    if len(preds) != len(cohort) or not (preds["SOPInstanceUID"].to_numpy() == cohort["SOPInstanceUID"].to_numpy()).all():
        raise ValueError("predictions cache misaligned with cohort")
    print(f"cohort: {len(cohort)} images; age <{AGE_CUT}: {(cohort['age'] < AGE_CUT).sum()} images "
          f"({cohort.loc[cohort['age'] < AGE_CUT, 'patient_id'].nunique()} patients)", flush=True)
    print("== age stratification ==", flush=True)
    age_stratified_analysis(cohort, preds)
    print("== oracle-threshold bootstrap variability (descriptive) ==", flush=True)
    oracle_bootstrap_analysis(cohort, preds)
    metadata = {
        "extends": "04_reports/rsna_operating_point_recovery_20260824 (script 45) using its predictions cache",
        "analyses": {
            "age_stratification": f"frozen-threshold metrics by age group (<{AGE_CUT} vs >={AGE_CUT} years) with patient-level bootstrap intervals",
            "oracle_threshold_bootstrap": "oracle (spec>=0.90, max sensitivity) and Youden thresholds recomputed on 1,000 patient-level bootstrap resamples; distribution width of the 'right' threshold; descriptive only, feeds no formal metric",
        },
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "NIH Patient ID"},
        "models_frozen": True,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("PASS: age stratification and oracle-threshold bootstrap written to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
