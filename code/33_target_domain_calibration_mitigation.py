"""Evaluate target-domain calibration with group-separated calibration/evaluation.

The 108 confirmed same-source PneumoniaMNIST test counterparts are split by
inferred patient/group. Calibration labels are used only to fit temperature
scaling or an intercept-only logit correction; evaluation groups remain held
out. This is a same-source feasibility analysis, not independent validation.
"""

from __future__ import annotations

import json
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
OUT = ROOT / "04_reports/mitigation_20260822/target_domain_calibration"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260822
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
MODELS = {
    "ResNet18": (ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth", "resnet18", 0.450),
    "MobileNetV3-Small": (ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth", "mobilenet_v3_small", 0.345),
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


def tensor_for(array: np.ndarray) -> torch.Tensor:
    image = Image.fromarray(array.astype(np.uint8), mode="L")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    return NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


@torch.no_grad()
def logits(model: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    out = []
    for start in range(0, len(tensors), 64):
        batch = torch.stack(tensors[start:start + 64]).to(DEVICE)
        value = model(batch)
        out.append((value[:, 1] - value[:, 0]).cpu().numpy())
    return np.concatenate(out)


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
        if mask.any(): value += float(mask.mean()) * abs(float(y[mask].mean() - p[mask].mean()))
    return value


def row_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "threshold": threshold, "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan, "balanced_accuracy": float(((tn / (tn + fp)) + (tp / (tp + fn))) / 2),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "nll": float(log_loss(y, p, labels=[0, 1])), "ece": ece(y, p),
        "predicted_positive_proportion": float(pred.mean()), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main() -> None:
    rng = random.Random(SEED)
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest["mapping_status"].eq("confirmed_match")].copy()
    arrays = np.load(NPZ_PATH)
    target_images = arrays["test_images"]
    groups = manifest[["patient_id", "pneumoniamnist_label"]].drop_duplicates().sort_values("patient_id")
    calibration_groups = []
    for label in [0, 1]:
        candidates = groups[groups.pneumoniamnist_label.eq(label)]["patient_id"].tolist()
        rng.shuffle(candidates)
        calibration_groups.extend(candidates[: len(candidates) // 2])
    calibration_groups = set(calibration_groups)
    manifest["calibration_split"] = np.where(manifest.patient_id.isin(calibration_groups), "calibration", "evaluation")
    tensors = [tensor_for(target_images[int(index)]) for index in manifest["pneumoniamnist_index"]]
    y = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    cal = manifest.calibration_split.eq("calibration").to_numpy()
    eval_mask = ~cal
    records = []
    params = {"seed": SEED, "calibration_groups": int(manifest.loc[cal, "patient_id"].nunique()), "evaluation_groups": int(manifest.loc[eval_mask, "patient_id"].nunique()), "calibration_images": int(cal.sum()), "evaluation_images": int(eval_mask.sum()), "split": "stratified by label at patient/group level", "same_source": True}
    for name, (checkpoint, arch, frozen_threshold) in MODELS.items():
        z = logits(build_model(arch, checkpoint), tensors)
        temperature = fit_temperature(z[cal], y[cal])
        intercept = fit_intercept(z[cal], y[cal])
        variants = {
            "raw_frozen_threshold": (sigmoid(z[eval_mask]), frozen_threshold, "none"),
            "target_temperature_p05": (sigmoid(z[eval_mask] / temperature), 0.5, "calibration_groups_only"),
            "target_intercept_p05": (sigmoid(z[eval_mask] + intercept), 0.5, "calibration_groups_only"),
        }
        for variant, (p, threshold, source) in variants.items():
            records.append({"model": name, "variant": variant, "calibration_temperature": temperature, "calibration_intercept": intercept, "parameter_source": source, **row_metrics(y[eval_mask], p, threshold)})
    pd.DataFrame(records).to_csv(OUT / "target_domain_calibration_metrics.csv", index=False)
    pd.DataFrame(manifest).to_csv(OUT / "calibration_evaluation_assignment.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
