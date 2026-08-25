"""Method-universality analyses on the RSNA cohort (script 47, zero re-inference).

Extends scripts 44-46 with two analyses that probe how universally the
evaluation and repair protocol applies:

1. Gender stratification of the frozen-threshold evaluation (male vs female
   images), completing the demographic stratification audit started in
   script 46 (age) and script 45 (view position). Same frozen checkpoints,
   frozen thresholds and patient-level bootstrap discipline (seed 20260805,
   1,000 resamples).

2. View-conditional intercept recalibration. Script 45 showed that a single
   pooled additive logit intercept fitted on a group-separated calibration
   pool restores the operating point on the full cohort, and that the raw
   failure concentrates in AP portable radiographs. This analysis asks whether
   the same single-parameter recipe also repairs the worst hidden stratum:
   one intercept is fitted per view position on calibration-pool images of
   that view only, and evaluated on held-out evaluation-set images of that
   view (0.5 decision threshold after correction). Comparators per view are
   the raw frozen threshold and the pooled (all-view) intercept. The fitted
   parameter is estimated once on the calibration pool; bootstrap intervals
   resample evaluation patients only, matching the script-45 discipline.

Inputs (no model inference):
- 04_reports/rsna_independent_domain_shift_20260823/cohort_selection.csv
- 04_reports/rsna_operating_point_recovery_20260824/predictions.csv
- 04_reports/rsna_operating_point_recovery_20260824/recalibration_split.csv

Outputs:
- gender_stratified_metrics.csv
- view_conditional_recalibration.csv
- metadata.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
COHORT_CSV = ROOT / "04_reports/rsna_independent_domain_shift_20260823/cohort_selection.csv"
RECOVERY_DIR = ROOT / "04_reports/rsna_operating_point_recovery_20260824"
OUT_DIR = ROOT / "04_reports/rsna_stratified_recalibration_universality_20260824"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000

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


def bootstrap_ci(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, threshold: float,
                 metrics: tuple[str, ...] = ("roc_auc", "balanced_accuracy", "sensitivity", "specificity")) -> dict:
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


def logits_of(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def fit_intercept(labels: np.ndarray, logits: np.ndarray) -> float:
    def loss(b: float) -> float:
        p = 1 / (1 + np.exp(-(logits + b)))
        return float(-np.mean(labels * np.log(np.clip(p, 1e-12, 1)) + (1 - labels) * np.log(np.clip(1 - p, 1e-12, 1))))

    return float(minimize_scalar(loss, bounds=(-10, 10), method="bounded").x)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-logits))


def gender_stratification(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for gender in ("M", "F"):
        sub = cohort[cohort["gender"] == gender]
        idx = sub.index.to_numpy()
        labels = sub["label"].to_numpy(dtype=int)
        groups = sub["patient_id"].to_numpy()
        for model_name, threshold in MODEL_THRESHOLDS.items():
            probs = preds.loc[idx, model_name].to_numpy()
            metrics = metric_set(labels, probs, threshold)
            ci = bootstrap_ci(labels, probs, groups, threshold)
            rows.append({
                "model": model_name, "gender": gender,
                "patients": int(sub["patient_id"].nunique()), "prevalence": float(labels.mean()),
                **{k: round(float(v), 4) if isinstance(v, float) else v for k, v in metrics.items()},
                **{f"{m}_ci_{bound}": round(ci[m][i], 4) for m in ci for i, bound in enumerate(("low", "high"))},
            })
        print(f"  gender {gender}: n={len(sub)} ({sub['patient_id'].nunique()} patients) done", flush=True)
    return pd.DataFrame(rows)


def view_conditional_recalibration(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    is_cal = cohort["recal_role"].eq("calibration").to_numpy()
    labels_all = cohort["label"].to_numpy(dtype=int)
    groups_all = cohort["patient_id"].to_numpy()
    views = cohort["view"].to_numpy()
    for model_name, frozen_threshold in MODEL_THRESHOLDS.items():
        logits = logits_of(preds[model_name].to_numpy())
        pooled_b = fit_intercept(labels_all[is_cal], logits[is_cal])
        for view in ("AP", "PA"):
            view_mask = views == view
            cal_mask = is_cal & view_mask
            eval_mask = ~is_cal & view_mask
            view_b = fit_intercept(labels_all[cal_mask], logits[cal_mask])
            variants = [
                ("raw_frozen_threshold", np.nan, frozen_threshold, sigmoid(logits)),
                ("pooled_intercept", pooled_b, 0.5, sigmoid(logits + pooled_b)),
                ("view_conditional_intercept", view_b, 0.5, sigmoid(logits + view_b)),
            ]
            for variant, fitted, threshold, probs_all in variants:
                labels = labels_all[eval_mask]
                probs = probs_all[eval_mask]
                groups = groups_all[eval_mask]
                metrics = metric_set(labels, probs, threshold)
                ci = bootstrap_ci(labels, probs, groups, threshold,
                                  metrics=("roc_auc", "balanced_accuracy", "sensitivity", "specificity"))
                rows.append({
                    "model": model_name, "view": view, "variant": variant,
                    "fitted_parameter": round(fitted, 4) if fitted == fitted else "",
                    "n": metrics["n"], "prevalence": round(float(labels.mean()), 4),
                    **{k: round(float(v), 4) for k, v in metrics.items() if k not in ("n", "threshold")},
                    "threshold": round(threshold, 4),
                    **{f"{m}_ci_{bound}": round(ci[m][i], 4) for m in ci for i, bound in enumerate(("low", "high"))},
                })
        print(f"  {model_name}: pooled intercept {pooled_b:+.4f}; view fits done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    cohort = pd.read_csv(COHORT_CSV)
    split = pd.read_csv(RECOVERY_DIR / "recalibration_split.csv", usecols=["SOPInstanceUID", "recal_role"])
    cohort = cohort.merge(split, on="SOPInstanceUID", how="left", validate="1:1")
    if cohort["recal_role"].isna().any():
        raise ValueError("recalibration split does not cover the cohort")
    preds = pd.read_csv(RECOVERY_DIR / "predictions.csv")
    if len(preds) != len(cohort) or not (preds["SOPInstanceUID"].to_numpy() == cohort["SOPInstanceUID"].to_numpy()).all():
        raise ValueError("predictions cache is not aligned with the cohort")
    print(f"cohort: {len(cohort)} images; gender M/F: "
          f"{int((cohort['gender'] == 'M').sum())}/{int((cohort['gender'] == 'F').sum())}", flush=True)

    print("== gender stratification ==", flush=True)
    gender_frame = gender_stratification(cohort, preds)
    gender_frame.to_csv(OUT_DIR / "gender_stratified_metrics.csv", index=False)

    print("== view-conditional intercept recalibration ==", flush=True)
    view_frame = view_conditional_recalibration(cohort, preds)
    view_frame.to_csv(OUT_DIR / "view_conditional_recalibration.csv", index=False)

    metadata = {
        "extends": "04_reports/rsna_operating_point_recovery_20260824 (script 45) using its predictions cache and recalibration split",
        "analyses": {
            "gender_stratification": "frozen-threshold metrics by recorded gender (M/F) with patient-level bootstrap intervals",
            "view_conditional_recalibration": "one additive logit intercept fitted per view position (AP/PA) on calibration-pool images of that view; evaluated per view on the held-out evaluation set at threshold 0.5; comparators are the raw frozen threshold and the pooled all-view intercept; fitted parameters estimated once, bootstrap resamples evaluation patients only",
        },
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "NIH Patient ID"},
        "models_frozen": True,
        "interpretation": "within-study method-reusability evidence: the same stratification audit and single-parameter repair recipe were applied without model-specific modification across the evaluated demographic and acquisition strata; effects remained checkpoint- and stratum-dependent; descriptive, not a deployable calibration",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"PASS: gender stratification and view-conditional recalibration written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
