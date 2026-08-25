"""Independent adult-cohort domain-shift evaluation (NIH ChestX-ray14).

Evaluates the frozen pediatric-trained models on an independent adult chest
radiograph cohort (NIH ChestX-ray14, text-mined labels) to demonstrate the
operating-point transport framework on truly independent data. This is a
domain-shift demonstration of the framework, NOT pediatric clinical
validation: the cohort is adult, the labels are report-mined rather than
gold-standard, and prevalence is controlled by sampling.

Cohort construction (from the extracted images_001 archive pool):
- cases: images whose Finding Labels include Pneumonia (single- or
  multi-label; the single-label-only pool in this archive is 18 images,
  too small for interval estimation, so the case definition was widened);
- controls: images with "No Finding", sampled at a 2:1 control-to-case
  ratio from patients disjoint from the case patients, capped at three
  images per patient.

The local archive subset yields only 65 pneumonia-labelled images from
48 patients, so this run is a small-sample proof of concept for the
transport framework; a larger independent cohort (for example the RSNA
Pneumonia Detection Challenge) is planned to supersede it.

Models (frozen, no retraining or refitting on this cohort):
- primary ResNet18 (threshold 0.450) and MobileNetV3-Small (0.345);
- full-budget multi-resolution branches: ResNet18-full (0.195) and
  MobileNetV3-Small-full (0.160), using their grayscale 224-pixel
  inference pipeline.

Metrics: ROC AUC, balanced accuracy, sensitivity/specificity/PPV at frozen
thresholds, Brier, ECE, predicted-positive rate, with 1,000 patient-level
bootstrap percentile intervals (seed 20260805). Also reports mean predicted
probabilities by class for direct comparison with the internal distribution.
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
NIH_DIR = ROOT / "01_data/external/nih_chestxray14"
ARCHIVE = NIH_DIR / "images_001.zip"
LABELS = NIH_DIR / "Data_Entry_2017_v2020.csv"
EXTRACT = NIH_DIR / "images"
OUT_DIR = ROOT / "04_reports/independent_domain_shift_20260823"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000
CONTROL_RATIO = 2
MAX_IMAGES_PER_PATIENT = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RGB_NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
GRAY_NORMALIZE = RGB_NORMALIZE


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
    return GRAY_NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


@torch.no_grad()
def infer(model: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    probs: list[float] = []
    for start in range(0, len(tensors), 64):
        logits = model(torch.stack(tensors[start:start + 64]).to(DEVICE))
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(probs)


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
    return {
        "n": int(len(labels)), "threshold": threshold,
        "roc_auc": float(roc_auc_score(labels, probs)), "pr_auc": float(average_precision_score(labels, probs)),
        "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
        "ppv": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "brier": float(brier_score_loss(labels, probs)), "ece": ece(labels, probs),
        "predicted_positive_rate": float(pred.mean()), "mean_prob_normal": float(probs[labels == 0].mean()), "mean_prob_pneumonia": float(probs[labels == 1].mean()),
    }


def bootstrap_ci(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, threshold: float) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    unique = np.unique(groups)
    out: dict[str, tuple[float, float]] = {}
    for metric in ("roc_auc", "sensitivity", "specificity"):
        values = []
        for _ in range(BOOTSTRAP_SAMPLES):
            sampled = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
            values.append(metric_set(labels[idx], probs[idx], threshold)[metric])
        out[metric] = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
    return out


def ensure_extracted() -> list[Path]:
    if not EXTRACT.is_dir():
        print(f"extracting {ARCHIVE.name} ...", flush=True)
        with zipfile.ZipFile(ARCHIVE) as archive:
            archive.extractall(EXTRACT)
    # The archive was packaged on macOS: real PNGs land in a nested
    # images/ subdirectory and __MACOSX holds AppleDouble "._*.png"
    # resource-fork files that are not decodable images.
    images = sorted(
        p for p in EXTRACT.rglob("*.png")
        if "__MACOSX" not in p.parts and not p.name.startswith("._")
    )
    if not images:
        raise RuntimeError(f"no usable PNG images found under {EXTRACT}")
    return images


def select_cohort(images: list[Path]) -> pd.DataFrame:
    rng = random.Random(SEED)
    available = {path.name for path in images}
    labels = pd.read_csv(LABELS)
    labels = labels[labels["Image Index"].isin(available)]
    cases = labels[labels["Finding Labels"].fillna("").str.contains("Pneumonia")].copy()
    cases["role"] = "case"
    case_patients = set(cases["Patient ID"])
    controls_pool = labels[labels["Finding Labels"].eq("No Finding") & ~labels["Patient ID"].isin(case_patients)].copy()
    controls_pool = controls_pool.groupby("Patient ID").head(MAX_IMAGES_PER_PATIENT)
    target_controls = min(len(cases) * CONTROL_RATIO, len(controls_pool))
    controls = controls_pool.sample(n=int(target_controls), random_state=SEED).copy()
    controls["role"] = "control"
    cohort = pd.concat([cases, controls], ignore_index=True)[["Image Index", "Finding Labels", "Patient ID", "Patient Age", "Patient Gender", "View Position", "role"]]
    cohort = cohort.rename(columns={"Image Index": "image", "Patient ID": "patient_id", "Patient Age": "age", "Patient Gender": "gender", "View Position": "view"})
    cohort["label"] = (cohort["role"] == "case").astype(int)
    return cohort


MODELS = {
    "ResNet18-pediatric": ("resnet18", ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth", 0.450, "rgb"),
    "MobileNetV3-Small-pediatric": ("mobilenet_v3_small", ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth", 0.345, "rgb"),
    "ResNet18-multires-full": ("resnet18", ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget/resnet18/best_multiresolution.pth", 0.195, "gray"),
    "MobileNetV3-Small-multires-full": ("mobilenet_v3_small", ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget/mobilenet_v3_small/best_multiresolution.pth", 0.160, "gray"),
}


def main() -> None:
    images = ensure_extracted()
    print(f"extracted images: {len(images)}", flush=True)
    cohort = select_cohort(images)
    print(f"cohort: {len(cohort)} images ({int(cohort.label.sum())} pneumonia, {int((cohort.label == 0).sum())} no-finding), {cohort.patient_id.nunique()} patients", flush=True)
    cohort.to_csv(OUT_DIR / "cohort_selection.csv", index=False)
    labels = cohort.label.to_numpy(dtype=int)
    groups = cohort.patient_id.to_numpy()
    image_paths = {path.name: path for path in images}
    tensors_rgb, tensors_gray = [], []
    for image_name in cohort.image:
        with Image.open(image_paths[image_name]) as image:
            tensors_rgb.append(rgb_tensor(image))
            tensors_gray.append(gray_tensor(image))
    rows = []
    for model_name, (architecture, checkpoint, threshold, pipeline) in MODELS.items():
        model = build_model(architecture, checkpoint)
        probs = infer(model, tensors_rgb if pipeline == "rgb" else tensors_gray)
        del model
        torch.cuda.empty_cache()
        metrics = metric_set(labels, probs, threshold)
        ci = bootstrap_ci(labels, probs, groups, threshold)
        rows.append({"model": model_name, "pipeline": pipeline, **metrics, "roc_auc_ci_low": round(ci["roc_auc"][0], 4), "roc_auc_ci_high": round(ci["roc_auc"][1], 4), "sensitivity_ci_low": round(ci["sensitivity"][0], 4), "sensitivity_ci_high": round(ci["sensitivity"][1], 4), "specificity_ci_low": round(ci["specificity"][0], 4), "specificity_ci_high": round(ci["specificity"][1], 4)})
        print(f"{model_name}: auc={metrics['roc_auc']:.4f} sens={metrics['sensitivity']:.4f} spec={metrics['specificity']:.4f} ppv={metrics['ppv']:.4f} mean_prob_normal={metrics['mean_prob_normal']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "domain_shift_metrics.csv", index=False)
    metadata = {
        "cohort": "NIH ChestX-ray14 (images_001 archive subset)", "selection": {"cases": "Finding Labels contains Pneumonia (single- or multi-label)", "controls": "No Finding, patient-disjoint, 2:1 ratio, <=3 images/patient", "seed": SEED},
        "interpretation": "independent, predominantly adult domain-shift demonstration and superseded small-sample proof of concept (65 pneumonia-labelled images / 48 patients); not pediatric clinical validation; labels are text-mined not gold-standard; the larger adjudicated RSNA cohort supersedes this run for the manuscript",
        "models_frozen": True, "thresholds": {name: value[2] for name, value in MODELS.items()},
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "NIH Patient ID"},
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
