"""RSNA operating-point recovery and robustness analyses (post-v13).

Extends the frozen-model RSNA independent domain-shift evaluation (script 44)
with four analyses that need per-image probabilities but no retraining:

1. Group-separated target-domain recalibration: a patient-level stratified
   split (seed 20260824) carves 20% of patients into a calibration pool and
   holds out the remaining 80% for evaluation. A single-parameter additive
   logit intercept and a single-parameter temperature divisor are fitted on
   calibration-pool images only (log-loss minimization); evaluation decisions
   use a 0.5 threshold after correction, with the raw frozen internal
   thresholds as the uncorrected comparator. A nested calibration-size curve
   (5%, 25%, 50%, 100% of the pool) quantifies how much target-domain
   labelling the intercept correction needs.
2. Overlap-exclusion sensitivity: the 85 patients shared with the earlier NIH
   images_001 proof-of-concept cohort are removed and the frozen-threshold
   metrics are recomputed, showing the v13 conclusions do not depend on them.
3. View-position stratification (AP vs PA): frozen-threshold metrics per view,
   probing hidden stratification of the operating-point failure.
4. Oracle-threshold rescue (descriptive only): thresholds that would restore
   specificity 0.90 / 0.97 on this cohort and the Youden-optimal threshold,
   quantifying how far the frozen thresholds sit from the shifted optimum.
   Oracle values are never used for the formal metrics.

Per-image probabilities are cached in predictions.csv so reruns skip DICOM
decoding and inference. All intervals are 95% patient-level percentile
bootstrap intervals (1,000 resamples, seed 20260805), consistent with the
internal and RSNA evaluation protocols.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
RSNA_DIR = ROOT / "01_data/external/rsna_pneumonia"
IMAGE_ROOT = RSNA_DIR / "mdai_rsna_project_images_2018-07-20"
MAPPINGS = RSNA_DIR / "pneumonia-challenge-dataset-mappings_2018.json"
COHORT_CSV = ROOT / "04_reports/rsna_independent_domain_shift_20260823/cohort_selection.csv"
NIH_COHORT_CSV = ROOT / "04_reports/independent_domain_shift_20260823/cohort_selection.csv"
OUT_DIR = ROOT / "04_reports/rsna_operating_point_recovery_20260824"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRED_CACHE = OUT_DIR / "predictions.csv"
RECAL_SPLIT_SEED = 20260824
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000
CAL_POOL_FRACTION = 0.20
CAL_SIZE_FRACTIONS = (0.05, 0.25, 0.50, 1.00)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RGB_NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

MODELS = {
    "ResNet18-pediatric": ("resnet18", ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth", 0.450, "rgb"),
    "MobileNetV3-Small-pediatric": ("mobilenet_v3_small", ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth", 0.345, "rgb"),
    "ResNet18-multires-full": ("resnet18", ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget/resnet18/best_multiresolution.pth", 0.195, "gray"),
    "MobileNetV3-Small-multires-full": ("mobilenet_v3_small", ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget/mobilenet_v3_small/best_multiresolution.pth", 0.160, "gray"),
}


def build_model(architecture: str, checkpoint: Path) -> nn.Module:
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    return model.to(DEVICE).eval()


def rgb_tensor(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return RGB_NORMALIZE(transforms.ToTensor()(image))


def gray_tensor(image: Image.Image) -> torch.Tensor:
    image = image.convert("L").resize((224, 224), Image.Resampling.BILINEAR)
    return RGB_NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


@torch.no_grad()
def infer(model: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    probs: list[float] = []
    for start in range(0, len(tensors), 64):
        logits = model(torch.stack(tensors[start:start + 64]).to(DEVICE))
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(probs)


def read_dcm_image(path: Path) -> Image.Image:
    dataset = pydicom.dcmread(path)
    array = dataset.pixel_array
    if dataset.PhotometricInterpretation == "MONOCHROME1":
        array = array.max() - array
    if array.dtype != np.uint8:
        array = (array / max(float(array.max()), 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(array, mode="L")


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
                 metrics: tuple[str, ...] = ("roc_auc", "sensitivity", "specificity")) -> dict:
    """One pass per resample computing all metrics (same seed discipline as script 44)."""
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


def load_predictions(cohort: pd.DataFrame) -> pd.DataFrame:
    if PRED_CACHE.is_file():
        cached = pd.read_csv(PRED_CACHE)
        if len(cached) == len(cohort) and set(cached["SOPInstanceUID"]) == set(cohort["SOPInstanceUID"]):
            print(f"loaded cached predictions: {PRED_CACHE}", flush=True)
            return cached
        raise ValueError("predictions cache does not match the cohort; delete it to regenerate")
    mappings = pd.read_json(MAPPINGS)
    paths = cohort[["SOPInstanceUID"]].merge(
        mappings[["SOPInstanceUID", "StudyInstanceUID", "SeriesInstanceUID"]], on="SOPInstanceUID", how="left",
    )
    if paths[["StudyInstanceUID", "SeriesInstanceUID"]].isna().any().any():
        raise ValueError("unmapped SOPInstanceUID encountered")
    dcm_paths = [
        IMAGE_ROOT / r.StudyInstanceUID / r.SeriesInstanceUID / f"{r.SOPInstanceUID}.dcm"
        for r in paths.itertuples()
    ]
    missing = [p for p in dcm_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} DICOM files missing, first: {missing[0]}")
    tensors_rgb, tensors_gray = [], []
    for i, path in enumerate(dcm_paths):
        image = read_dcm_image(path)
        tensors_rgb.append(rgb_tensor(image))
        tensors_gray.append(gray_tensor(image))
        if (i + 1) % 2000 == 0:
            print(f"decoded {i + 1}/{len(dcm_paths)}", flush=True)
    out = cohort[["SOPInstanceUID"]].copy()
    for model_name, (architecture, checkpoint, _threshold, pipeline) in MODELS.items():
        model = build_model(architecture, checkpoint)
        out[model_name] = infer(model, tensors_rgb if pipeline == "rgb" else tensors_gray)
        del model
        torch.cuda.empty_cache()
        print(f"inference done: {model_name}", flush=True)
    out.to_csv(PRED_CACHE, index=False)
    return out


def logits_of(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def fit_intercept(labels: np.ndarray, logits: np.ndarray) -> float:
    def loss(b: float) -> float:
        p = 1 / (1 + np.exp(-(logits + b)))
        return float(-np.mean(labels * np.log(np.clip(p, 1e-12, 1)) + (1 - labels) * np.log(np.clip(1 - p, 1e-12, 1))))

    return float(minimize_scalar(loss, bounds=(-10, 10), method="bounded").x)


def fit_temperature(labels: np.ndarray, logits: np.ndarray) -> float:
    def loss(t: float) -> float:
        p = 1 / (1 + np.exp(-(logits / t)))
        return float(-np.mean(labels * np.log(np.clip(p, 1e-12, 1)) + (1 - labels) * np.log(np.clip(1 - p, 1e-12, 1))))

    return float(minimize_scalar(loss, bounds=(0.05, 20), method="bounded").x)


def recalibration_analysis(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    patients = cohort[["patient_id", "label"]].drop_duplicates("patient_id")
    rng = np.random.default_rng(RECAL_SPLIT_SEED)
    cal_patients: list[int] = []
    for label_value in (0, 1):
        pool = patients.loc[patients["label"] == label_value, "patient_id"].to_numpy()
        pool = pool[rng.permutation(len(pool))]
        cal_patients.extend(pool[: int(round(len(pool) * CAL_POOL_FRACTION))].tolist())
    cal_set = set(cal_patients)
    is_cal = cohort["patient_id"].isin(cal_set).to_numpy()
    cohort = cohort.assign(recal_role=np.where(is_cal, "calibration", "evaluation"))
    cohort.to_csv(OUT_DIR / "recalibration_split.csv", index=False)
    print(f"recalibration split: {is_cal.sum()} calibration images ({len(cal_set)} patients), "
          f"{(~is_cal).sum()} evaluation images ({cohort.loc[~is_cal, 'patient_id'].nunique()} patients)", flush=True)

    labels = cohort["label"].to_numpy(dtype=int)
    groups = cohort["patient_id"].to_numpy()
    rows: list[dict] = []
    for model_name, (_arch, _ckpt, frozen_threshold, _pipeline) in MODELS.items():
        probs = preds[model_name].to_numpy()
        logits = logits_of(probs)
        cal_idx, eval_idx = np.flatnonzero(is_cal), np.flatnonzero(~is_cal)
        cal_pool_order = np.random.default_rng(RECAL_SPLIT_SEED).permutation(len(cal_idx))

        variants = {"raw": (None, frozen_threshold)}
        intercept = fit_intercept(labels[cal_idx], logits[cal_idx])
        temperature = fit_temperature(labels[cal_idx], logits[cal_idx])
        variants["intercept"] = (1 / (1 + np.exp(-(logits + intercept))), 0.5)
        variants["temperature"] = (1 / (1 + np.exp(-(logits / temperature))), 0.5)
        for variant, (adj_probs, threshold) in variants.items():
            eval_probs = probs if adj_probs is None else adj_probs
            metrics = metric_set(labels[eval_idx], eval_probs[eval_idx], threshold)
            ci = bootstrap_ci(labels[eval_idx], eval_probs[eval_idx], groups[eval_idx], threshold,
                              metrics=("roc_auc", "balanced_accuracy", "sensitivity", "specificity"))
            rows.append({
                "model": model_name, "variant": variant, "cal_pool_fraction": 1.0 if variant != "raw" else np.nan,
                "fitted_parameter": np.nan if variant == "raw" else (intercept if variant == "intercept" else temperature),
                **{k: round(v, 4) for k, v in metrics.items()},
                **{f"{m}_ci_{side}": round(ci[m][0 if side == "low" else 1], 4)
                   for m in ci for side in ("low", "high")},
            })
            print(f"  {model_name} {variant}: BA={metrics['balanced_accuracy']:.4f} spec={metrics['specificity']:.4f} "
                  f"sens={metrics['sensitivity']:.4f}", flush=True)

        for fraction in CAL_SIZE_FRACTIONS:
            take = int(round(len(cal_idx) * fraction))
            sub_idx = cal_idx[cal_pool_order[:take]]
            b = fit_intercept(labels[sub_idx], logits[sub_idx])
            adj = 1 / (1 + np.exp(-(logits + b)))
            metrics = metric_set(labels[eval_idx], adj[eval_idx], 0.5)
            rows.append({
                "model": model_name, "variant": "intercept_size_curve", "cal_pool_fraction": fraction,
                "fitted_parameter": b, **{k: round(v, 4) for k, v in metrics.items()},
            })
        print(f"{model_name}: intercept={intercept:+.4f} temperature={temperature:.4f}; size curve done", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "recalibration_metrics.csv", index=False)
    return frame


def overlap_exclusion_analysis(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    nih_cohort = pd.read_csv(NIH_COHORT_CSV)
    overlap_patients = set(cohort["patient_id"]) & set(nih_cohort["patient_id"])
    keep = ~cohort["patient_id"].isin(overlap_patients).to_numpy()
    labels = cohort["label"].to_numpy(dtype=int)[keep]
    groups = cohort["patient_id"].to_numpy()[keep]
    rows = []
    for model_name, (_arch, _ckpt, threshold, _pipeline) in MODELS.items():
        probs = preds[model_name].to_numpy()[keep]
        metrics = metric_set(labels, probs, threshold)
        ci = bootstrap_ci(labels, probs, groups, threshold)
        rows.append({"model": model_name, "excluded_patients": len(overlap_patients),
                     **{k: round(v, 4) for k, v in metrics.items()},
                     **{f"{m}_ci_{side}": round(ci[m][0 if side == "low" else 1], 4)
                        for m in ci for side in ("low", "high")}})
        print(f"  overlap-excluded {model_name}: auc={metrics['roc_auc']:.4f} spec={metrics['specificity']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "overlap_exclusion_metrics.csv", index=False)
    return frame


def view_stratified_analysis(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels_all = cohort["label"].to_numpy(dtype=int)
    groups_all = cohort["patient_id"].to_numpy()
    for view in sorted(cohort["view"].unique()):
        mask = cohort["view"].eq(view).to_numpy()
        labels, groups = labels_all[mask], groups_all[mask]
        for model_name, (_arch, _ckpt, threshold, _pipeline) in MODELS.items():
            probs = preds[model_name].to_numpy()[mask]
            metrics = metric_set(labels, probs, threshold)
            ci = bootstrap_ci(labels, probs, groups, threshold)
            rows.append({"model": model_name, "view": view, "prevalence": round(float(labels.mean()), 4),
                         **{k: round(v, 4) for k, v in metrics.items()},
                         **{f"{m}_ci_{side}": round(ci[m][0 if side == "low" else 1], 4)
                            for m in ci for side in ("low", "high")}})
        print(f"  view {view}: n={mask.sum()} done", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "view_stratified_metrics.csv", index=False)
    return frame


def oracle_threshold_analysis(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    labels = cohort["label"].to_numpy(dtype=int)
    rows = []
    for model_name, (_arch, _ckpt, frozen_threshold, _pipeline) in MODELS.items():
        probs = preds[model_name].to_numpy()
        fpr, tpr, thresholds = roc_curve(labels, probs)
        row: dict = {"model": model_name, "frozen_threshold": frozen_threshold,
                     "frozen_specificity": round(metric_set(labels, probs, frozen_threshold)["specificity"], 4)}
        for target in (0.90, 0.97):
            ok = np.flatnonzero((1 - fpr) >= target)
            best = ok[np.argmax(tpr[ok])]
            row[f"oracle_threshold_spec_{target:.2f}"] = round(float(thresholds[best]), 4)
            row[f"sensitivity_at_spec_{target:.2f}"] = round(float(tpr[best]), 4)
        youden = int(np.argmax(tpr - fpr))
        row["youden_threshold"] = round(float(thresholds[youden]), 4)
        row["youden_sensitivity"] = round(float(tpr[youden]), 4)
        row["youden_specificity"] = round(float(1 - fpr[youden]), 4)
        rows.append(row)
        print(f"  oracle {model_name}: frozen {frozen_threshold} -> spec0.90 thr {row['oracle_threshold_spec_0.90']}, "
              f"youden {row['youden_threshold']}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "oracle_thresholds.csv", index=False)
    return frame


def main() -> None:
    cohort = pd.read_csv(COHORT_CSV)
    if cohort.groupby("patient_id")["label"].nunique().max() != 1:
        raise ValueError("patient-level label inconsistency in cohort")
    preds = load_predictions(cohort)
    if not (preds["SOPInstanceUID"].to_numpy() == cohort["SOPInstanceUID"].to_numpy()).all():
        merged = cohort[["SOPInstanceUID"]].merge(preds, on="SOPInstanceUID", how="left")
        if merged[list(MODELS)].isna().any().any():
            raise ValueError("predictions cache misaligned with cohort")
        preds = merged

    print("== group-separated target-domain recalibration ==", flush=True)
    recalibration_analysis(cohort, preds)
    print("== overlap-exclusion sensitivity ==", flush=True)
    overlap_exclusion_analysis(cohort, preds)
    print("== view-position stratification ==", flush=True)
    view_stratified_analysis(cohort, preds)
    print("== oracle-threshold rescue (descriptive) ==", flush=True)
    oracle_threshold_analysis(cohort, preds)

    metadata = {
        "extends": "04_reports/rsna_independent_domain_shift_20260823 (script 44)",
        "analyses": {
            "recalibration": {
                "split": f"patient-level stratified, seed {RECAL_SPLIT_SEED}; calibration pool {CAL_POOL_FRACTION:.0%} of patients, evaluation on the held-out remainder",
                "corrections": "single-parameter additive logit intercept and temperature divisor fitted on calibration images only (log loss); decisions at 0.5 after correction; raw frozen thresholds as comparator",
                "size_curve_fractions_of_pool": list(CAL_SIZE_FRACTIONS),
            },
            "overlap_exclusion": "removes the 85 patients shared with the NIH images_001 proof-of-concept cohort and recomputes frozen-threshold metrics",
            "view_stratification": "AP vs PA frozen-threshold metrics (hidden-stratification probe)",
            "oracle_thresholds": "descriptive rescue only; never used for formal metrics",
        },
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "NIH Patient ID"},
        "models_frozen": True,
        "predictions_cache": "predictions.csv (per-image probabilities for the four frozen checkpoints)",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("PASS: RSNA operating-point recovery analyses written to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
