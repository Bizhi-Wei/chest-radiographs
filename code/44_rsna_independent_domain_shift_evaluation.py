"""Independent adult-cohort domain-shift evaluation (RSNA Pneumonia Detection Challenge 2018).

Evaluates the frozen pediatric-trained models on the RSNA Pneumonia Detection
Challenge cohort, an independent adult chest-radiograph collection derived
from NIH ChestX-ray14 with adjudicated radiologist labels. This is a
domain-shift demonstration of the operating-point transport framework on
truly independent data, NOT pediatric clinical validation: the cohort is
adult, and cases are pneumonia-like lung opacities by radiograph, not
microbiologically confirmed pneumonia.

Data chain (official RSNA-hosted files, Kaggle-free):
- mdai_rsna_project_images_2018-07-20/<StudyUID>/<SeriesUID>/<SOPUID>.dcm
- pneumonia-challenge-annotations-adjudicated-kaggle_2018.json (MD.ai export;
  the "Calculated" label group carries the finalized image-level class:
  Normal / No Lung Opacity-Not Normal / Lung Opacity; zero class conflicts)
- pneumonia-challenge-dataset-mappings_2018.json (SOP UID -> original NIH
  image id -> NIH Patient ID via Data_Entry_2017_v2020.csv; 100% matched)

Cohort construction:
- cases: images whose finalized class is Lung Opacity (7,106);
- controls: images whose finalized class is Normal, sampled at a 2:1
  control-to-case ratio from patients disjoint from the case patients,
  capped at three images per patient (NIH Patient ID is the grouping unit);
- "No Lung Opacity / Not Normal" images are excluded from both arms.

Patient overlap with the previously evaluated NIH ChestX-ray14 images_001
subset cohort (04_reports/independent_domain_shift_20260823) is quantified
and recorded in metadata.json; neither cohort overlaps the pediatric
training collection.

Models (frozen, no retraining or refitting on this cohort): primary ResNet18
(threshold 0.450) and MobileNetV3-Small (0.345); full-budget
multi-resolution branches ResNet18-full (0.195) and MobileNetV3-Small-full
(0.160) with their grayscale 224-pixel inference pipeline.

Metrics: ROC AUC, PR AUC, sensitivity/specificity/PPV at frozen thresholds,
Brier, ECE, predicted-positive rate, with 1,000 patient-level bootstrap
percentile intervals (seed 20260805). Mean predicted probabilities by class
are reported for comparison with the internal distribution.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
RSNA_DIR = ROOT / "01_data/external/rsna_pneumonia"
IMAGE_ROOT = RSNA_DIR / "mdai_rsna_project_images_2018-07-20"
ANNOTATIONS = RSNA_DIR / "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json"
MAPPINGS = RSNA_DIR / "pneumonia-challenge-dataset-mappings_2018.json"
NIH_LABELS = ROOT / "01_data/external/nih_chestxray14/Data_Entry_2017_v2020.csv"
NIH_COHORT_CSV = ROOT / "04_reports/independent_domain_shift_20260823/cohort_selection.csv"
OUT_DIR = ROOT / "04_reports/rsna_independent_domain_shift_20260823"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000
CONTROL_RATIO = 2
MAX_IMAGES_PER_PATIENT = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RGB_NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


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


def load_labels() -> pd.DataFrame:
    """Finalized image-level class per SOP UID from the Calculated label group."""
    with open(ANNOTATIONS, encoding="utf-8") as handle:
        project = json.load(handle)
    label_name: dict[str, str] = {}
    for group in project["labelGroups"]:
        for label in group.get("labels", []):
            label_name[label["id"]] = (group["name"], label["name"].strip())
    rows = [
        (a["SOPInstanceUID"], label_name[a["labelId"]][1])
        for a in project["datasets"][0]["annotations"]
        if label_name.get(a.get("labelId"), ("", ""))[0] == "Calculated"
    ]
    frame = pd.DataFrame(rows, columns=["SOPInstanceUID", "cls"])
    conflicts = frame.groupby("SOPInstanceUID")["cls"].nunique()
    if (conflicts > 1).any():
        raise ValueError("conflicting Calculated labels detected")
    return frame.drop_duplicates("SOPInstanceUID").reset_index(drop=True)


def build_cohort() -> pd.DataFrame:
    labels = load_labels()
    mappings = pd.read_json(MAPPINGS)
    cohort = mappings.merge(labels, on="SOPInstanceUID", how="inner")
    nih = pd.read_csv(NIH_LABELS)
    cohort = cohort.merge(
        nih[["Image Index", "Patient ID", "Patient Age", "Patient Gender", "View Position"]],
        left_on="img_id", right_on="Image Index", how="left",
    )
    if cohort["Patient ID"].isna().any():
        raise ValueError("unmapped NIH Patient ID encountered")
    cohort["dcm_path"] = cohort.apply(
        lambda r: IMAGE_ROOT / r["StudyInstanceUID"] / r["SeriesInstanceUID"] / f"{r['SOPInstanceUID']}.dcm",
        axis=1,
    )
    cases = cohort[cohort["cls"].eq("Lung Opacity")].copy()
    cases["role"] = "case"
    case_patients = set(cases["Patient ID"])
    controls_pool = cohort[cohort["cls"].eq("Normal") & ~cohort["Patient ID"].isin(case_patients)].copy()
    controls_pool = controls_pool.groupby("Patient ID").head(MAX_IMAGES_PER_PATIENT)
    target_controls = min(len(cases) * CONTROL_RATIO, len(controls_pool))
    controls = controls_pool.sample(n=int(target_controls), random_state=SEED).copy()
    controls["role"] = "control"
    selected = pd.concat([cases, controls], ignore_index=True)
    selected["label"] = (selected["role"] == "case").astype(int)
    selected = selected.rename(columns={
        "img_id": "nih_image", "Patient ID": "patient_id",
        "Patient Age": "age", "Patient Gender": "gender", "View Position": "view",
    })
    keep = ["SOPInstanceUID", "nih_image", "patient_id", "age", "gender", "view", "cls", "role", "label", "dcm_path"]
    return selected[keep]


MODELS = {
    "ResNet18-pediatric": ("resnet18", ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth", 0.450, "rgb"),
    "MobileNetV3-Small-pediatric": ("mobilenet_v3_small", ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth", 0.345, "rgb"),
    "ResNet18-multires-full": ("resnet18", ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget/resnet18/best_multiresolution.pth", 0.195, "gray"),
    "MobileNetV3-Small-multires-full": ("mobilenet_v3_small", ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget/mobilenet_v3_small/best_multiresolution.pth", 0.160, "gray"),
}


def read_dcm_image(path: Path) -> Image.Image:
    dataset = pydicom.dcmread(path)
    array = dataset.pixel_array
    if dataset.PhotometricInterpretation == "MONOCHROME1":
        array = array.max() - array
    if array.dtype != np.uint8:
        array = (array / max(float(array.max()), 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(array, mode="L")


def main() -> None:
    cohort = build_cohort()
    print(
        f"cohort: {len(cohort)} images ({int(cohort.label.sum())} lung opacity, "
        f"{int((cohort.label == 0).sum())} normal), {cohort.patient_id.nunique()} patients",
        flush=True,
    )
    missing = [p for p in cohort["dcm_path"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} DICOM files missing, first: {missing[0]}")

    overlap = {"patients": None, "images": None}
    if NIH_COHORT_CSV.is_file():
        nih_cohort = pd.read_csv(NIH_COHORT_CSV)
        overlap = {
            "patients": int(len(set(cohort["patient_id"]) & set(nih_cohort["patient_id"]))),
            "images": int(len(set(cohort["nih_image"]) & set(nih_cohort["image"]))),
        }
        print(f"overlap with NIH images_001 cohort: {overlap['patients']} patients, {overlap['images']} images", flush=True)

    cohort_out = cohort.drop(columns=["dcm_path"])
    cohort_out.to_csv(OUT_DIR / "cohort_selection.csv", index=False)
    labels = cohort.label.to_numpy(dtype=int)
    groups = cohort.patient_id.to_numpy()

    tensors_rgb, tensors_gray = [], []
    for i, path in enumerate(cohort["dcm_path"]):
        image = read_dcm_image(Path(path))
        tensors_rgb.append(rgb_tensor(image))
        tensors_gray.append(gray_tensor(image))
        if (i + 1) % 2000 == 0:
            print(f"decoded {i + 1}/{len(cohort)}", flush=True)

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
        "cohort": "RSNA Pneumonia Detection Challenge 2018 (derived from NIH ChestX-ray14; adjudicated radiologist labels)",
        "source_files": {
            "images": "mdai_rsna_project_images_2018-07-20 (30,000 DICOM, JPEG baseline, MONOCHROME2)",
            "annotations": "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json (Calculated label group; zero class conflicts)",
            "mappings": "pneumonia-challenge-dataset-mappings_2018.json (100% NIH Patient ID match)",
        },
        "selection": {"cases": "Calculated class == Lung Opacity", "controls": "Calculated class == Normal, patient-disjoint, 2:1 ratio, <=3 images/patient", "excluded_class": "No Lung Opacity / Not Normal", "seed": SEED},
        "grouping_unit": "NIH Patient ID (12,233 unique patients in the labelled pool)",
        "overlap_with_nih_images001_cohort": overlap,
        "interpretation": "independent, predominantly adult domain-shift demonstration; not pediatric clinical validation; cases are radiographic pneumonia-like lung opacities, not microbiologically confirmed pneumonia",
        "models_frozen": True, "thresholds": {name: value[2] for name, value in MODELS.items()},
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "NIH Patient ID"},
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
