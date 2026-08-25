"""Grouping-rule sensitivity analysis for the leakage-controlled evaluation.

The entire primary evaluation rests on patient/group identifiers inferred
from filenames. This script quantifies how sensitive the frozen-model
internal-test conclusions are to that inference rule by rebuilding the
70/15/15 stratified group split three times with the same seed-42 exact
subset-sum algorithm and different grouping rules:

- primary: PNEUMONIA by person<N>, NORMAL by NORMAL2-IM-<n> or IM-<n>
  (the project rule, variant A);
- strict:  NORMAL additionally merged by IM number alone so that
  IM-<n> and NORMAL2-IM-<n> form one group (variant B);
- loose:   every image is its own group, i.e. patient-level correlation is
  ignored and the split becomes image-level (variant C).

The frozen primary checkpoints (ResNet18 at 0.450, MobileNetV3-Small at
0.345) are evaluated on each variant's test set with patient/group
bootstrap intervals under that variant's grouping. Cross-split overlap of
primary-rule patient ids is reported for every variant to make the leakage
mechanism explicit. No model is retrained; no threshold is re-selected.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "04_reports/clean_rebuild_20260706/patient_split_manifest.csv"
CHECKPOINTS = {
    "ResNet18": (ROOT / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth", "resnet18", 0.450),
    "MobileNetV3-Small": (ROOT / "03_models_and_outputs/output_clean_20260706/baselines/mobilenet_v3/best_mobilenet_v3.pth", "mobilenet_v3_small", 0.345),
}
OUT_DIR = ROOT / "04_reports/grouping_sensitivity_20260823"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])
PRIMARY_RULE = "PNEUMONIA by person<N>; NORMAL by NORMAL2-IM-<n>/IM-<n>"


def primary_patient_id(stem: str, label: str) -> str:
    if label == "PNEUMONIA":
        match = re.search(r"(person\d+)", stem, flags=re.IGNORECASE)
    else:
        match = re.search(r"(NORMAL2-IM-\d+|IM-\d+)", stem, flags=re.IGNORECASE)
    return match.group(1).upper() if match else stem.upper()


def strict_patient_id(stem: str, label: str) -> str:
    if label == "PNEUMONIA":
        return primary_patient_id(stem, label)
    match = re.search(r"IM-(\d+)", stem, flags=re.IGNORECASE)
    return f"IM-{int(match.group(1))}" if match else stem.upper()


def loose_patient_id(stem: str, label: str) -> str:
    return f"{label[0]}__{stem.upper()}"


VARIANTS = {
    "A_primary": (primary_patient_id, "primary rule"),
    "B_strict": (strict_patient_id, "strict: NORMAL merged by IM number"),
    "C_loose": (loose_patient_id, "loose: image-level groups"),
}


def subset_sum(groups: list[tuple[str, int]], target: int, rng: random.Random) -> set[str] | None:
    """Exact-count group selection (mirrors the primary split algorithm)."""
    order = list(range(len(groups)))
    rng.shuffle(order)
    parents: dict[int, tuple[int, int] | None] = {0: None}
    for index in order:
        weight = groups[index][1]
        for current in sorted(list(parents), reverse=True):
            new_sum = current + weight
            if new_sum > target or new_sum in parents:
                continue
            parents[new_sum] = (current, index)
        if target in parents:
            break
    if target not in parents:
        return None
    selected: set[str] = set()
    current = target
    while current:
        previous, index = parents[current]
        selected.add(groups[index][0])
        current = previous
    return selected


def split_class(records: list[dict], seed: int) -> dict[str, str]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        by_group[row["group_id"]].append(row)
    groups = sorted((group_id, len(rows)) for group_id, rows in by_group.items())
    total = len(records)
    target_train = round(total * 0.70)
    target_val = round(total * 0.15)
    target_test = total - target_train - target_val
    for attempt in range(2000):
        rng = random.Random(seed + attempt * 1009)
        val_ids = subset_sum(groups, target_val, rng)
        if val_ids is None:
            continue
        remaining = [group for group in groups if group[0] not in val_ids]
        test_ids = subset_sum(remaining, target_test, rng)
        if test_ids is None:
            continue
        assignment = {}
        for group_id, _ in groups:
            if group_id in val_ids:
                assignment[group_id] = "val"
            elif group_id in test_ids:
                assignment[group_id] = "test"
            else:
                assignment[group_id] = "train"
        counts = Counter(assignment[row["group_id"]] for row in records)
        if counts == Counter({"train": target_train, "val": target_val, "test": target_test}):
            return assignment
    raise RuntimeError("could not reach exact 70/15/15 image counts")


def build_model(architecture: str, checkpoint: Path) -> nn.Module:
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    return model.to(DEVICE).eval()


@torch.no_grad()
def infer_paths(model: nn.Module, paths: list[Path]) -> np.ndarray:
    probs: list[float] = []
    for start in range(0, len(paths), 64):
        batch = []
        for path in paths[start:start + 64]:
            with Image.open(path) as image:
                batch.append(EVAL_TRANSFORM(image.convert("RGB")))
        logits = model(torch.stack(batch).to(DEVICE))
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(probs)


def metric_set(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = probs >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)), "accuracy": float(accuracy_score(labels, pred)), "f1": float(f1_score(labels, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
        "roc_auc": float(roc_auc_score(labels, probs)), "pr_auc": float(average_precision_score(labels, probs)),
    }


def bootstrap_ci(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, threshold: float) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    unique = np.unique(groups)
    out: dict[str, tuple[float, float]] = {}
    for metric in ("accuracy", "specificity", "roc_auc"):
        values = []
        for _ in range(BOOTSTRAP_SAMPLES):
            sampled = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
            values.append(metric_set(labels[idx], probs[idx], threshold)[metric])
        out[metric] = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
    return out


def main() -> None:
    split_root = ROOT / "01_data/chest_xray_patient_split_dedup_clean"
    records = []
    for split_name in ("train", "val", "test"):
        for path in sorted((split_root / split_name).glob("*/*")):
            stem = path.stem
            for prefix in ("orig_train__", "orig_val__", "orig_test__"):
                if stem.lower().startswith(prefix):
                    stem = stem[len(prefix):]
                    break
            label = path.parent.name.upper()
            records.append({"stem": stem, "label": label, "path": path, "primary_id": primary_patient_id(stem, label)})
    assert len(records) == 5824, len(records)

    split_rows, metric_rows, overlap_rows = [], [], []
    for variant, (rule, description) in VARIANTS.items():
        for record in records:
            record["group_id"] = rule(record["stem"], record["label"])
        for offset, label in enumerate(("NORMAL", "PNEUMONIA")):
            subset = [r for r in records if r["label"] == label]
            label_assignment = split_class(subset, SEED + offset * 100_000)
            for record in subset:
                record["split"] = label_assignment[record["group_id"]]
        test_records = [r for r in records if r["split"] == "test"]
        for label in ("NORMAL", "PNEUMONIA"):
            for split_name in ("train", "val", "test"):
                sub = [r for r in records if r["label"] == label and r["split"] == split_name]
                split_rows.append({"variant": variant, "label": label, "split": split_name, "images": len(sub), "groups": len({r["group_id"] for r in sub})})
        # Cross-split overlap of primary-rule patient ids under this variant's split.
        by_split_primary = defaultdict(set)
        for record in records:
            by_split_primary[record["primary_id"]].add(record["split"])
        overlapping = sum(1 for splits in by_split_primary.values() if len(splits) > 1)
        overlap_rows.append({"variant": variant, "primary_rule_patients_in_multiple_splits": overlapping, "total_primary_rule_patients": len(by_split_primary)})
        labels = np.asarray([0 if r["label"] == "NORMAL" else 1 for r in test_records])
        groups = np.asarray([r["group_id"] for r in test_records], dtype=object)
        paths = [r["path"] for r in test_records]
        for model_name, (checkpoint, arch, threshold) in CHECKPOINTS.items():
            model = build_model(arch, checkpoint)
            probs = infer_paths(model, paths)
            del model
            torch.cuda.empty_cache()
            metrics = metric_set(labels, probs, threshold)
            ci = bootstrap_ci(labels, probs, groups, threshold)
            metric_rows.append({"variant": variant, "grouping_rule": description, "model": model_name, "threshold": threshold, **metrics, "test_groups": int(len(np.unique(groups))), "accuracy_ci_low": round(ci["accuracy"][0], 4), "accuracy_ci_high": round(ci["accuracy"][1], 4), "specificity_ci_low": round(ci["specificity"][0], 4), "specificity_ci_high": round(ci["specificity"][1], 4), "roc_auc_ci_low": round(ci["roc_auc"][0], 4), "roc_auc_ci_high": round(ci["roc_auc"][1], 4)})
            print(f"[{variant}] {model_name}: acc={metrics['accuracy']:.4f} spec={metrics['specificity']:.4f} auc={metrics['roc_auc']:.4f} groups={len(np.unique(groups))}", flush=True)
    splits_frame = pd.DataFrame(split_rows)
    metrics_frame = pd.DataFrame(metric_rows)
    overlaps_frame = pd.DataFrame(overlap_rows)
    splits_frame.to_csv(OUT_DIR / "grouping_sensitivity_splits.csv", index=False)
    metrics_frame.to_csv(OUT_DIR / "grouping_sensitivity_metrics.csv", index=False)
    overlaps_frame.to_csv(OUT_DIR / "grouping_sensitivity_overlap.csv", index=False)
    (OUT_DIR / "metadata.json").write_text(json.dumps({"seed": SEED, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES, "split_algorithm": "exact subset-sum 70/15/15 per class, identical to the primary split", "primary_rule": PRIMARY_RULE, "models_frozen": True, "thresholds": {name: value[2] for name, value in CHECKPOINTS.items()}}, indent=2), encoding="utf-8")
    print(metrics_frame.to_string(index=False))


if __name__ == "__main__":
    main()
