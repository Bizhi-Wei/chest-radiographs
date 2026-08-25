"""Evaluate the trained multi-resolution branch under resolution shift."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("PNEUMONIA_MR_DATASET_DIR", str(ROOT / "01_data/chest_xray_patient_split_dedup_clean")))
RUN_DIR = Path(os.environ.get("PNEUMONIA_MR_OUT_DIR", str(ROOT / "04_reports/mitigation_20260822/multiresolution_training")))
CHECKPOINT = RUN_DIR / "best_resnet18_multiresolution.pth"
META = RUN_DIR / "metadata.json"
MANIFEST = ROOT / "01_data/manifests/pneumoniamnist_source_disjoint_stress_test.csv"
NPZ_PATH = ROOT / "01_data/external/pneumoniamnist.npz"
OUT = RUN_DIR
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def tensor_from_pil(image: Image.Image, resolution: int) -> torch.Tensor:
    image = image.convert("L")
    if resolution != 224:
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    return NORMALIZE(transforms.ToTensor()(image.convert("RGB")))


class FixedResolution:
    def __init__(self, resolution: int) -> None: self.resolution = resolution
    def __call__(self, image: Image.Image) -> torch.Tensor: return tensor_from_pil(image, self.resolution)


def model() -> nn.Module:
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False))
    return net.to(DEVICE).eval()


@torch.no_grad()
def infer(net: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    ys, ps = [], []
    for x, y in loader:
        z = net(x.to(DEVICE))
        ys.extend(y.numpy().tolist()); ps.extend(torch.softmax(z, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(ys), np.asarray(ps)


@torch.no_grad()
def infer_tensors(net: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    out = []
    for i in range(0, len(tensors), 64):
        z = net(torch.stack(tensors[i:i + 64]).to(DEVICE))
        out.extend(torch.softmax(z, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(out)


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "threshold": threshold, "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "specificity": float(tn / (tn + fp)), "sensitivity": float(tp / (tp + fn)), "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
    threshold = float(json.loads(META.read_text(encoding="utf-8"))["threshold"])
    net = model()
    rows = []
    for resolution in [224, 160, 112, 64, 32, 28]:
        ds = datasets.ImageFolder(str(DATASET_DIR / "test"), transform=FixedResolution(resolution))
        y, p = infer(net, DataLoader(ds, batch_size=64, shuffle=False, num_workers=0))
        rows.append({"evaluation": "internal_test", "resolution": resolution, **metrics(y, p, threshold)})
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest.mapping_status.eq("confirmed_match")].copy()
    arrays = np.load(NPZ_PATH)["test_images"]
    y = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    tensors_28 = [tensor_from_pil(Image.fromarray(arrays[int(i)], mode="L"), 28) for i in manifest.pneumoniamnist_index]
    source_tensors = []
    for row in manifest.itertuples(index=False):
        label_name = "NORMAL" if int(row.pneumoniamnist_label) == 0 else "PNEUMONIA"
        source_path = DATASET_DIR / "test" / label_name / str(row.destination_name)
        with Image.open(source_path) as source_image:
            source_tensors.append(tensor_from_pil(source_image, 224))
    p28, p224 = infer_tensors(net, tensors_28), infer_tensors(net, source_tensors)
    target_row = {"evaluation": "same_source_paired_test", "resolution": 28, **metrics(y, p28, threshold)}
    source_pred, shifted_pred = p224 >= threshold, p28 >= threshold
    normal_correct = (y == 0) & ~source_pred
    pneu_correct = (y == 1) & source_pred
    target_row.update({"groups": int(manifest.patient_id.nunique()), "hcr_normal": float(((y == 0) & normal_correct & shifted_pred).sum() / max(normal_correct.sum(), 1)), "hcr_pneumonia": float(((y == 1) & pneu_correct & ~shifted_pred).sum() / max(pneu_correct.sum(), 1)), "source_specificity": float(((y == 0) & ~source_pred).sum() / (y == 0).sum()), "source_sensitivity": float(((y == 1) & source_pred).sum() / (y == 1).sum())})
    rows.append(target_row)
    pd.DataFrame(rows).to_csv(OUT / "multiresolution_mitigation_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__": main()
