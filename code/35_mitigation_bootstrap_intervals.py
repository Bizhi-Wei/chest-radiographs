"""Patient/group bootstrap intervals for the exploratory mitigation results.

Part A resamples the 68 groups of the 108-image held-out-source-matched
same-source stress subset for the multi-resolution trained branch. Part B
resamples the 34 evaluation groups of the group-separated target-domain
recalibration analysis for both frozen primary models. Percentile intervals
use 1,000 resamples; resamples that cannot support a metric are excluded for
that metric and the valid count is recorded. This is uncertainty reporting
for the existing exploratory analyses; no new model is trained or selected.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, log_loss, roc_auc_score
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "01_data/manifests/pneumoniamnist_source_disjoint_stress_test.csv"
NPZ_PATH = ROOT / "01_data/external/pneumoniamnist.npz"
DATASET_DIR = Path(os.environ.get("PNEUMONIA_MR_DATASET_DIR", str(ROOT / "01_data/chest_xray_patient_split_dedup_clean")))
MR_RUN_DIR = ROOT / "04_reports/mitigation_20260822/multiresolution_training"
FULL_BUDGET_ROOT = ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget"
OUT = ROOT / "04_reports/mitigation_20260822/mitigation_bootstrap_intervals.csv"
SEED = 20260822
BOOTSTRAP_SAMPLES = 1_000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
PRIMARY_MODELS = {
    "ResNet18": (ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth", "resnet18", 0.450),
    "MobileNetV3-Small": (ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth", "mobilenet_v3_small", 0.345),
}


def build_model(architecture: str, checkpoint: Path, two_class: bool = True) -> nn.Module:
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    return model.to(DEVICE).eval()


def tensor_from_pil(image: Image.Image, resolution: int) -> torch.Tensor:
    image = image.convert("L")
    if resolution != 224:
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    return NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


@torch.no_grad()
def infer_tensors(net: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    out = []
    for i in range(0, len(tensors), 64):
        z = net(torch.stack(tensors[i:i + 64]).to(DEVICE))
        out.extend(torch.softmax(z, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(out)


@torch.no_grad()
def logits_of(net: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    out = []
    for i in range(0, len(tensors), 64):
        z = net(torch.stack(tensors[i:i + 64]).to(DEVICE))
        out.extend((z[:, 1] - z[:, 0]).cpu().numpy().tolist())
    return np.asarray(out)


def confusion(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int] | None:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    value = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & ((p <= edges[i + 1]) if i == bins - 1 else (p < edges[i + 1]))
        if mask.any():
            value += float(mask.mean()) * abs(float(y[mask].mean()) - p[mask].mean())
    return value


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    result = minimize(lambda x: log_loss(y, sigmoid(z / np.exp(x[0])), labels=[0, 1]), [0.0], method="Nelder-Mead")
    return float(max(np.exp(result.x[0]), 1e-3))


def fit_intercept(z: np.ndarray, y: np.ndarray) -> float:
    result = minimize(lambda x: log_loss(y, sigmoid(z + x[0]), labels=[0, 1]), [0.0], method="BFGS")
    return float(result.x[0])


def interval(values: list[float]) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def bootstrap_groups(groups: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    unique = np.unique(groups)
    sampled = rng.choice(unique, size=len(unique), replace=True)
    return [np.flatnonzero(groups == g) for g in sampled]


def part_a_rows(rng: np.random.Generator) -> list[dict]:
    branches = [
        ("ResNet18-multires-3epoch", MR_RUN_DIR, "best_resnet18_multiresolution.pth", "resnet18", "threshold_0.120"),
        ("ResNet18-multires-full", FULL_BUDGET_ROOT / "resnet18", "best_multiresolution.pth", "resnet18", None),
        ("MobileNetV3-Small-multires-full", FULL_BUDGET_ROOT / "mobilenet_v3_small", "best_multiresolution.pth", "mobilenet_v3_small", None),
    ]
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest.mapping_status.eq("confirmed_match")].copy()
    arrays = np.load(NPZ_PATH)["test_images"]
    y = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    groups = manifest.patient_id.to_numpy()
    tensors_28 = [tensor_from_pil(Image.fromarray(arrays[int(i)], mode="L"), 28) for i in manifest.pneumoniamnist_index]
    source_tensors = []
    for row in manifest.itertuples(index=False):
        label_name = "NORMAL" if int(row.pneumoniamnist_label) == 0 else "PNEUMONIA"
        with Image.open(DATASET_DIR / "test" / label_name / str(row.destination_name)) as source_image:
            source_tensors.append(tensor_from_pil(source_image, 224))
    all_rows: list[dict] = []
    for label, run_dir, checkpoint_name, arch, fixed_variant in branches:
        threshold = float(json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))["threshold"])
        variant = fixed_variant or f"threshold_{threshold:.3f}"
        net = build_model(arch, run_dir / checkpoint_name)
        p28, p224 = infer_tensors(net, tensors_28), infer_tensors(net, source_tensors)
        del net
        torch.cuda.empty_cache()
        source_correct_normal = (y == 0) & (p224 < threshold)
        shifted_positive = p28 >= threshold
        series: dict[str, list[float]] = {k: [] for k in ("balanced_accuracy", "specificity", "sensitivity", "roc_auc", "pr_auc", "hcr_normal")}
        valid_counts = {k: 0 for k in series}
        for _ in range(BOOTSTRAP_SAMPLES):
            idx = np.concatenate(bootstrap_groups(groups, rng))
            yb, pb = y[idx], p28[idx]
            tn, fp, fn, tp = confusion(yb, pb >= threshold)
            if tn + fp and tp + fn:
                series["balanced_accuracy"].append(((tn / (tn + fp)) + (tp / (tp + fn))) / 2)
                series["specificity"].append(tn / (tn + fp))
                series["sensitivity"].append(tp / (tp + fn))
                valid_counts["balanced_accuracy"] += 1; valid_counts["specificity"] += 1; valid_counts["sensitivity"] += 1
            if len(np.unique(yb)) == 2:
                series["roc_auc"].append(float(roc_auc_score(yb, pb)))
                series["pr_auc"].append(float(average_precision_score(yb, pb)))
                valid_counts["roc_auc"] += 1; valid_counts["pr_auc"] += 1
            base = source_correct_normal[idx]
            crossed = base & shifted_positive[idx]
            if base.sum() > 0:
                series["hcr_normal"].append(float(crossed.sum() / base.sum()))
                valid_counts["hcr_normal"] += 1
        tn, fp, fn, tp = confusion(y, p28 >= threshold)
        point = {"balanced_accuracy": ((tn / (tn + fp)) + (tp / (tp + fn))) / 2, "specificity": tn / (tn + fp), "sensitivity": tp / (tp + fn), "roc_auc": float(roc_auc_score(y, p28)), "pr_auc": float(average_precision_score(y, p28)), "hcr_normal": float((source_correct_normal & shifted_positive).sum() / max(source_correct_normal.sum(), 1))}
        for metric, values in series.items():
            low, high = interval(values)
            all_rows.append({"analysis": "multiresolution_stress_subset", "model": label, "variant": variant, "metric": metric, "n_groups": 68, "point": round(point[metric], 6), "ci_low": round(low, 6), "ci_high": round(high, 6), "bootstrap_valid": valid_counts[metric], "bootstrap_samples": BOOTSTRAP_SAMPLES})
    return all_rows


def part_b_rows(rng: np.random.Generator) -> list[dict]:
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest.mapping_status.eq("confirmed_match")].copy()
    arrays = np.load(NPZ_PATH)
    target_images = arrays["test_images"]
    split_rng = random.Random(SEED)
    patient_groups = manifest[["patient_id", "pneumoniamnist_label"]].drop_duplicates().sort_values("patient_id")
    calibration_groups = []
    for label in [0, 1]:
        candidates = patient_groups[patient_groups.pneumoniamnist_label.eq(label)]["patient_id"].tolist()
        split_rng.shuffle(candidates)
        calibration_groups.extend(candidates[: len(candidates) // 2])
    calibration_groups = set(calibration_groups)
    manifest["calibration_split"] = np.where(manifest.patient_id.isin(calibration_groups), "calibration", "evaluation")
    tensors = [tensor_from_pil(Image.fromarray(target_images[int(i)], mode="L"), 28) for i in manifest["pneumoniamnist_index"]]
    y_all = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    eval_mask = manifest.calibration_split.eq("evaluation").to_numpy()
    cal_mask = ~eval_mask
    y, groups = y_all[eval_mask], manifest.patient_id.to_numpy()[eval_mask]
    rows = []
    for name, (checkpoint, arch, frozen_threshold) in PRIMARY_MODELS.items():
        z_all = logits_of(build_model(arch, checkpoint), tensors)
        temperature = fit_temperature(z_all[cal_mask], y_all[cal_mask])
        intercept = fit_intercept(z_all[cal_mask], y_all[cal_mask])
        variants = {
            "raw_frozen_threshold": (sigmoid(z_all[eval_mask]), frozen_threshold),
            "target_temperature_p05": (sigmoid(z_all[eval_mask] / temperature), 0.5),
            "target_intercept_p05": (sigmoid(z_all[eval_mask] + intercept), 0.5),
        }
        for variant, (p, threshold) in variants.items():
            point: dict[str, float] = {}
            series: dict[str, list[float]] = {k: [] for k in ("specificity", "sensitivity", "balanced_accuracy", "brier", "ece")}
            valid_counts = {k: 0 for k in series}
            for _ in range(BOOTSTRAP_SAMPLES):
                idx = np.concatenate(bootstrap_groups(groups, rng))
                yb, pb = y[idx], p[idx]
                tn, fp, fn, tp = confusion(yb, pb >= threshold)
                if tn + fp and tp + fn:
                    series["specificity"].append(tn / (tn + fp))
                    series["sensitivity"].append(tp / (tp + fn))
                    series["balanced_accuracy"].append(((tn / (tn + fp)) + (tp / (tp + fn))) / 2)
                    for k in ("specificity", "sensitivity", "balanced_accuracy"):
                        valid_counts[k] += 1
                series["brier"].append(float(brier_score_loss(yb, pb)))
                series["ece"].append(ece(yb, pb))
                valid_counts["brier"] += 1; valid_counts["ece"] += 1
            tn, fp, fn, tp = confusion(y, p >= threshold)
            point = {"specificity": tn / (tn + fp), "sensitivity": tp / (tp + fn), "balanced_accuracy": ((tn / (tn + fp)) + (tp / (tp + fn))) / 2, "brier": float(brier_score_loss(y, p)), "ece": ece(y, p)}
            for metric, values in series.items():
                low, high = interval(values)
                rows.append({"analysis": "target_domain_calibration", "model": name, "variant": variant, "metric": metric, "n_groups": 34, "point": round(point[metric], 6), "ci_low": round(low, 6), "ci_high": round(high, 6), "bootstrap_valid": valid_counts[metric], "bootstrap_samples": BOOTSTRAP_SAMPLES})
    return rows


def part_c_rows(rng: np.random.Generator) -> list[dict]:
    """Bootstrap intervals for the stacked evaluation (script 37)."""
    split_rng = random.Random(SEED)
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest.mapping_status.eq("confirmed_match")].copy()
    arrays = np.load(NPZ_PATH)
    target_images = arrays["test_images"]
    patient_groups = manifest[["patient_id", "pneumoniamnist_label"]].drop_duplicates().sort_values("patient_id")
    calibration_groups = []
    for label in [0, 1]:
        candidates = patient_groups[patient_groups.pneumoniamnist_label.eq(label)]["patient_id"].tolist()
        split_rng.shuffle(candidates)
        calibration_groups.extend(candidates[: len(candidates) // 2])
    calibration_groups = set(calibration_groups)
    manifest["calibration_split"] = np.where(manifest.patient_id.isin(calibration_groups), "calibration", "evaluation")
    tensors = [tensor_from_pil(Image.fromarray(target_images[int(i)], mode="L"), 28) for i in manifest["pneumoniamnist_index"]]
    y_all = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    eval_mask = manifest.calibration_split.eq("evaluation").to_numpy()
    cal_mask = ~eval_mask
    y, groups = y_all[eval_mask], manifest.patient_id.to_numpy()[eval_mask]
    rows = []
    branches = {"ResNet18": ("resnet18", FULL_BUDGET_ROOT / "resnet18"), "MobileNetV3-Small": ("mobilenet_v3_small", FULL_BUDGET_ROOT / "mobilenet_v3_small")}
    for name, (arch, run_dir) in branches.items():
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        frozen_threshold = float(metadata["threshold"])
        z_all = logits_of(build_model(arch, run_dir / "best_multiresolution.pth"), tensors)
        temperature = fit_temperature(z_all[cal_mask], y_all[cal_mask])
        intercept = fit_intercept(z_all[cal_mask], y_all[cal_mask])
        variants = {"raw_validation_threshold": (sigmoid(z_all[eval_mask]), frozen_threshold), "target_temperature_p05": (sigmoid(z_all[eval_mask] / temperature), 0.5), "target_intercept_p05": (sigmoid(z_all[eval_mask] + intercept), 0.5)}
        for variant, (p, threshold) in variants.items():
            series: dict[str, list[float]] = {k: [] for k in ("specificity", "sensitivity", "balanced_accuracy", "brier", "ece")}
            valid_counts = {k: 0 for k in series}
            for _ in range(BOOTSTRAP_SAMPLES):
                idx = np.concatenate(bootstrap_groups(groups, rng))
                yb, pb = y[idx], p[idx]
                tn, fp, fn, tp = confusion(yb, pb >= threshold)
                if tn + fp and tp + fn:
                    series["specificity"].append(tn / (tn + fp))
                    series["sensitivity"].append(tp / (tp + fn))
                    series["balanced_accuracy"].append(((tn / (tn + fp)) + (tp / (tp + fn))) / 2)
                    for k in ("specificity", "sensitivity", "balanced_accuracy"):
                        valid_counts[k] += 1
                series["brier"].append(float(brier_score_loss(yb, pb)))
                series["ece"].append(ece(yb, pb))
                valid_counts["brier"] += 1; valid_counts["ece"] += 1
            tn, fp, fn, tp = confusion(y, p >= threshold)
            point = {"specificity": tn / (tn + fp), "sensitivity": tp / (tp + fn), "balanced_accuracy": ((tn / (tn + fp)) + (tp / (tp + fn))) / 2, "brier": float(brier_score_loss(y, p)), "ece": ece(y, p)}
            for metric, values in series.items():
                low, high = interval(values)
                rows.append({"analysis": "stacked_full_budget_multiresolution", "model": name, "variant": variant, "metric": metric, "n_groups": 34, "point": round(point[metric], 6), "ci_low": round(low, 6), "ci_high": round(high, 6), "bootstrap_valid": valid_counts[metric], "bootstrap_samples": BOOTSTRAP_SAMPLES})
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = part_a_rows(rng) + part_b_rows(rng) + part_c_rows(rng)
    frame = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
