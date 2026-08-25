"""Run a frozen-model multiresolution transportability feasibility experiment."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "01_data" / "chest_xray_patient_split_dedup_clean"
MANIFEST = ROOT / "04_reports" / "clean_rebuild_20260706" / "patient_split_manifest.csv"
OUT = ROOT / "04_reports" / "transportability_preliminary"
OUT.mkdir(parents=True, exist_ok=True)

RESOLUTIONS = [224, 160, 112, 64, 32, 28]
BATCH_SIZE = 64
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20260822
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_CONFIG = {
    "ResNet18": {
        "checkpoint": ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth",
        "threshold": 0.450,
        "architecture": "resnet18",
    },
    "MobileNetV3-Small": {
        "checkpoint": ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth",
        "threshold": 0.345,
        "architecture": "mobilenet_v3_small",
    },
}

NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def build_model(architecture: str, checkpoint: Path) -> nn.Module:
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    else:
        raise ValueError(architecture)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def image_tensor(path: Path, resolution: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("L")
        if resolution != 224:
            image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
        else:
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
        return NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


@torch.no_grad()
def infer(model: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    outputs = []
    for start in range(0, len(tensors), BATCH_SIZE):
        batch = torch.stack(tensors[start : start + BATCH_SIZE]).to(DEVICE)
        logits = model(batch)
        binary_logit = logits[:, 1] - logits[:, 0]
        outputs.append(torch.sigmoid(binary_logit).cpu().numpy())
    return np.concatenate(outputs)


def metric(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    normal = labels == 0
    pneumonia = labels == 1
    specificity = float((predictions[normal] == 0).mean())
    sensitivity = float((predictions[pneumonia] == 1).mean())
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "specificity": specificity,
        "sensitivity": sensitivity,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "predicted_positive_proportion": float(predictions.mean()),
    }


def hcr_metrics(
    labels: np.ndarray,
    source_probabilities: np.ndarray,
    shifted_probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    source_predictions = source_probabilities >= threshold
    shifted_predictions = shifted_probabilities >= threshold
    normal_source_correct = (labels == 0) & ~source_predictions
    pneumonia_source_correct = (labels == 1) & source_predictions
    normal_harm = normal_source_correct & shifted_predictions
    pneumonia_harm = pneumonia_source_correct & ~shifted_predictions
    return {
        "hcr_normal": float(normal_harm.sum() / normal_source_correct.sum()),
        "hcr_pneumonia": float(pneumonia_harm.sum() / pneumonia_source_correct.sum()),
        "hcr_normal_numerator": float(normal_harm.sum()),
        "hcr_normal_denominator": float(normal_source_correct.sum()),
        "hcr_pneumonia_numerator": float(pneumonia_harm.sum()),
        "hcr_pneumonia_denominator": float(pneumonia_source_correct.sum()),
        "probability_shift_mean_normal": float((shifted_probabilities[labels == 0] - source_probabilities[labels == 0]).mean()),
        "probability_shift_mean_pneumonia": float((shifted_probabilities[labels == 1] - source_probabilities[labels == 1]).mean()),
    }


def oracle_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    best = (-1.0, 0.0)
    for threshold in candidates:
        score = balanced_accuracy_score(labels, probabilities >= threshold)
        if score > best[0] or (score == best[0] and threshold < best[1]):
            best = (float(score), float(threshold))
    return best[1], best[0]


def group_bootstrap(
    rows: list[dict[str, object]],
    source_probabilities: np.ndarray,
    shifted_probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, list[float]]:
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["patient_id"])].append(index)
    group_indices = list(groups.values())
    rng = random.Random(BOOTSTRAP_SEED)
    values = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        selected = [index for _ in group_indices for index in rng.choice(group_indices)]
        sample_labels = labels[selected]
        if np.unique(sample_labels).size < 2:
            continue
        source_metric = metric(sample_labels, source_probabilities[selected], threshold)
        shifted_metric = metric(sample_labels, shifted_probabilities[selected], threshold)
        hcr = hcr_metrics(
            sample_labels,
            source_probabilities[selected],
            shifted_probabilities[selected],
            threshold,
        )
        values["balanced_accuracy_drop"].append(source_metric["balanced_accuracy"] - shifted_metric["balanced_accuracy"])
        values["shifted_specificity"].append(shifted_metric["specificity"])
        values["shifted_sensitivity"].append(shifted_metric["sensitivity"])
        values["hcr_normal"].append(hcr["hcr_normal"])
        values["hcr_pneumonia"].append(hcr["hcr_pneumonia"])
    return {
        key: [float(np.percentile(series, 2.5)), float(np.percentile(series, 97.5))]
        for key, series in values.items()
    }


def main() -> None:
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest["split"].eq("test")].copy()
    if manifest.empty:
        raise RuntimeError("No internal test images found")
    rows = []
    for record in manifest.itertuples(index=False):
        label = int(str(record.label) == "PNEUMONIA")
        path = DATA_DIR / "test" / str(record.label) / str(record.destination_name)
        if not path.exists():
            raise FileNotFoundError(path)
        rows.append({"path": path, "label": label, "patient_id": str(record.patient_id)})
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    source_probabilities_by_model = {}
    output_rows = []

    for model_name, config in MODEL_CONFIG.items():
        model = build_model(str(config["architecture"]), Path(config["checkpoint"]))
        threshold = float(config["threshold"])
        source_tensors = [image_tensor(row["path"], 224) for row in rows]
        source_probabilities = infer(model, source_tensors)
        source_probabilities_by_model[model_name] = source_probabilities
        source_metrics = metric(labels, source_probabilities, threshold)
        for resolution in RESOLUTIONS:
            tensors = [image_tensor(row["path"], resolution) for row in rows]
            shifted_probabilities = infer(model, tensors)
            shifted_metrics = metric(labels, shifted_probabilities, threshold)
            hcr = hcr_metrics(labels, source_probabilities, shifted_probabilities, threshold)
            oracle_t, oracle_ba = oracle_threshold(labels, shifted_probabilities)
            bootstrap = group_bootstrap(rows, source_probabilities, shifted_probabilities, labels, threshold)
            record = {
                "model": model_name,
                "resolution": resolution,
                "n": len(rows),
                "groups": len({str(row["patient_id"]) for row in rows}),
                "threshold": threshold,
                "source_balanced_accuracy": source_metrics["balanced_accuracy"],
                "shifted_balanced_accuracy": shifted_metrics["balanced_accuracy"],
                "balanced_accuracy_drop": source_metrics["balanced_accuracy"] - shifted_metrics["balanced_accuracy"],
                "shifted_specificity": shifted_metrics["specificity"],
                "shifted_sensitivity": shifted_metrics["sensitivity"],
                "shifted_roc_auc": shifted_metrics["roc_auc"],
                "shifted_pr_auc": shifted_metrics["pr_auc"],
                "hcr_normal": hcr["hcr_normal"],
                "hcr_pneumonia": hcr["hcr_pneumonia"],
                "hcr_normal_numerator": hcr["hcr_normal_numerator"],
                "hcr_normal_denominator": hcr["hcr_normal_denominator"],
                "hcr_pneumonia_numerator": hcr["hcr_pneumonia_numerator"],
                "hcr_pneumonia_denominator": hcr["hcr_pneumonia_denominator"],
                "probability_shift_mean_normal": hcr["probability_shift_mean_normal"],
                "probability_shift_mean_pneumonia": hcr["probability_shift_mean_pneumonia"],
                "target_oracle_threshold_descriptive_only": oracle_t,
                "target_oracle_balanced_accuracy_descriptive_only": oracle_ba,
                "threshold_rescue_gap_descriptive_only": oracle_ba - shifted_metrics["balanced_accuracy"],
            }
            for key, interval in bootstrap.items():
                record[f"{key}_95ci_low"] = interval[0]
                record[f"{key}_95ci_high"] = interval[1]
            output_rows.append(record)

    output_path = OUT / "multiresolution_transportability_metrics.csv"
    pd.DataFrame(output_rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    metadata = {
        "device": str(DEVICE),
        "resolutions": RESOLUTIONS,
        "models": list(MODEL_CONFIG),
        "n_test_images": len(rows),
        "n_patient_groups": len({str(row["patient_id"]) for row in rows}),
        "inference_policy": "frozen checkpoints and frozen internal-validation thresholds; no target optimization used for formal metrics",
        "oracle_policy": "descriptive-only target-label threshold rescue analysis",
    }
    (OUT / "multiresolution_transportability_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(output_path)
    print(pd.DataFrame(output_rows).to_string(index=False))


if __name__ == "__main__":
    main()
