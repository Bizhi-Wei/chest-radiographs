"""Stacked mitigation evaluation: full-budget multi-resolution branch plus
group-separated target-domain recalibration.

For each architecture trained by script 36, the 108-image stress subset is
split with the same stratified group partition as scripts 33/35 (34
calibration groups, 34 evaluation groups, seed 20260822). On 28-pixel
stress-subset logits, temperature and intercept corrections are fitted on
calibration-group labels only and evaluated on the held-out evaluation
groups. The raw variant applies the branch's internal-validation-selected
threshold. This measures whether augmenting retraining with target-domain
recalibration recovers more of the collapsed operating point than either
strategy alone. Same-source feasibility analysis; not independent validation.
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
RUN_ROOT = Path(os.environ.get("PNEUMONIA_MR_OUT_ROOT", str(ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget")))
OUT = ROOT / "04_reports/mitigation_20260822/stacked_mitigation_metrics.csv"
SEED = 20260822
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
ARCHS = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3-Small"}


def build_model(arch: str, checkpoint: Path) -> nn.Module:
    if arch == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    return model.to(DEVICE).eval()


def tensor_for(array: np.ndarray) -> torch.Tensor:
    image = Image.fromarray(array.astype(np.uint8), mode="L")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    return NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


@torch.no_grad()
def logits_of(model: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    out = []
    for start in range(0, len(tensors), 64):
        z = model(torch.stack(tensors[start:start + 64]).to(DEVICE))
        out.extend((z[:, 1] - z[:, 0]).cpu().numpy().tolist())
    return np.asarray(out)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    result = minimize(lambda x: log_loss(y, sigmoid(z / np.exp(x[0])), labels=[0, 1]), [0.0], method="Nelder-Mead")
    return float(max(np.exp(result.x[0]), 1e-3))


def fit_intercept(z: np.ndarray, y: np.ndarray) -> float:
    result = minimize(lambda x: log_loss(y, sigmoid(z + x[0]), labels=[0, 1]), [0.0], method="BFGS")
    return float(result.x[0])


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    value = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & ((p <= edges[i + 1]) if i == bins - 1 else (p < edges[i + 1]))
        if mask.any():
            value += float(mask.mean()) * abs(float(y[mask].mean()) - p[mask].mean())
    return value


def row_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "threshold": threshold, "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"), "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"), "balanced_accuracy": float(((tn / (tn + fp)) + (tp / (tp + fn))) / 2) if tn + fp and tp + fn else float("nan"), "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p)), "nll": float(log_loss(y, p, labels=[0, 1])), "ece": ece(y, p), "predicted_positive_proportion": float((p >= threshold).mean()), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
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
    tensors = [tensor_for(target_images[int(i)]) for i in manifest["pneumoniamnist_index"]]
    y_all = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    eval_mask = manifest.calibration_split.eq("evaluation").to_numpy()
    cal_mask = ~eval_mask
    records = []
    for arch, label in ARCHS.items():
        run_dir = RUN_ROOT / arch
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        frozen_threshold = float(metadata["threshold"])
        z = logits_of(build_model(arch, run_dir / "best_multiresolution.pth"), tensors)
        temperature = fit_temperature(z[cal_mask], y_all[cal_mask])
        intercept = fit_intercept(z[cal_mask], y_all[cal_mask])
        variants = {
            "raw_validation_threshold": (sigmoid(z[eval_mask]), frozen_threshold, "none"),
            "target_temperature_p05": (sigmoid(z[eval_mask] / temperature), 0.5, "calibration_groups_only"),
            "target_intercept_p05": (sigmoid(z[eval_mask] + intercept), 0.5, "calibration_groups_only"),
        }
        for variant, (p, threshold, source) in variants.items():
            records.append({"model": label, "analysis": "full_budget_multiresolution_plus_calibration", "variant": variant, "epochs_trained": metadata["epochs_trained"], "calibration_temperature": temperature, "calibration_intercept": intercept, "parameter_source": source, **row_metrics(y_all[eval_mask], p, threshold)})
    frame = pd.DataFrame(records)
    frame.to_csv(OUT, index=False)
    print(frame.drop(columns=["tn", "fp", "fn", "tp"]).to_string(index=False))


if __name__ == "__main__":
    main()
