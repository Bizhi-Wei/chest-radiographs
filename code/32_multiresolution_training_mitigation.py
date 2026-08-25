"""Train and evaluate a resolution-augmented ResNet18 mitigation branch.

The training transform samples a low-resolution canvas before resizing to the
224-pixel model input. Validation and test labels are never used for model or
threshold selection. This is an exploratory mitigation experiment for the
same-source resolution stress test, not an independent external validation.
"""

from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("PNEUMONIA_MR_DATASET_DIR", str(ROOT / "01_data/chest_xray_patient_split_dedup_clean")))
OUT = Path(os.environ.get("PNEUMONIA_MR_OUT_DIR", str(ROOT / "04_reports/mitigation_20260822/multiresolution_training")))
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260822
IMAGE_SIZE = 224
TRAIN_RESOLUTIONS = (224, 160, 112, 64, 32, 28)
EPOCHS = int(os.environ.get("PNEUMONIA_MR_EPOCHS", "25"))
BATCH_SIZE = int(os.environ.get("PNEUMONIA_MR_BATCH_SIZE", "64"))
LR = 1e-4
PATIENCE = int(os.environ.get("PNEUMONIA_MR_PATIENCE", "7"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
NORMALIZE = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiResolutionTransform:
    def __init__(self, resolutions: tuple[int, ...], train: bool) -> None:
        self.resolutions = resolutions
        self.train = train

    def __call__(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("L")
        resolution = random.choice(self.resolutions) if self.train else IMAGE_SIZE
        if resolution != IMAGE_SIZE:
            image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        if self.train:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image = transforms.functional.adjust_brightness(image, random.uniform(0.85, 1.15))
                image = transforms.functional.adjust_contrast(image, random.uniform(0.85, 1.15))
        tensor = transforms.ToTensor()(image.convert("RGB"))
        return transforms.Normalize(*NORMALIZE)(tensor)


def make_loaders() -> tuple[DataLoader, DataLoader, DataLoader]:
    train = datasets.ImageFolder(str(DATASET_DIR / "train"), transform=MultiResolutionTransform(TRAIN_RESOLUTIONS, True))
    val = datasets.ImageFolder(str(DATASET_DIR / "val"), transform=MultiResolutionTransform((IMAGE_SIZE,), False))
    test = datasets.ImageFolder(str(DATASET_DIR / "test"), transform=MultiResolutionTransform((IMAGE_SIZE,), False))
    targets = np.asarray([sample[1] for sample in train.samples])
    counts = np.bincount(targets, minlength=2)
    weights = (1.0 / counts)[targets]
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(train), replacement=True)
    # Windows-backed workspace execution is kept single-process for deterministic,
    # deadlock-free loading; GPU acceleration remains enabled for model steps.
    workers = 0
    kwargs = {"num_workers": workers, "pin_memory": DEVICE.type == "cuda"}
    if workers:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    return (
        DataLoader(train, batch_size=BATCH_SIZE, sampler=sampler, **kwargs),
        DataLoader(val, batch_size=BATCH_SIZE, shuffle=False, **kwargs),
        DataLoader(test, batch_size=BATCH_SIZE, shuffle=False, **kwargs),
    )


def build_model() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(DEVICE)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, probs = [], []
    for images, target in loader:
        logits = model(images.to(DEVICE, non_blocking=True))
        labels.extend(target.numpy().tolist())
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(labels, dtype=int), np.asarray(probs, dtype=float)


def metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "sensitivity": float(recall_score(labels, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "predicted_positive_proportion": float(pred.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    candidates = np.arange(0.01, 1.0, 0.005)
    scores = [(f1_score(labels, probs >= t, zero_division=0), balanced_accuracy_score(labels, probs >= t), t) for t in candidates]
    return float(max(scores, key=lambda x: (x[0], x[1], -x[2]))[2])


def main() -> None:
    seed_everything()
    train_loader, val_loader, test_loader = make_loaders()
    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    best_state, best_val = None, -np.inf
    history = []
    stale = 0
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, target in train_loader:
            images, target = images.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                loss = criterion(model(images), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * len(target)
            seen += len(target)
        scheduler.step()
        val_labels, val_probs = predict(model, val_loader)
        val = metrics(val_labels, val_probs, 0.5)
        history.append({"epoch": epoch + 1, "train_loss": running_loss / seen, **{f"val_{k}": v for k, v in val.items()}})
        score = val["balanced_accuracy"]
        if score > best_val:
            best_val, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
        print(f"epoch {epoch + 1}/{EPOCHS} train_loss={running_loss / seen:.4f} val_balanced_accuracy={score:.4f} best={best_val:.4f} stale={stale}", flush=True)
    assert best_state is not None
    model.load_state_dict(best_state)
    val_labels, val_probs = predict(model, val_loader)
    threshold = choose_threshold(val_labels, val_probs)
    test_labels, test_probs = predict(model, test_loader)
    rows = [{"split": "validation", **metrics(val_labels, val_probs, threshold)}, {"split": "test", **metrics(test_labels, test_probs, threshold)}]
    torch.save(model.state_dict(), OUT / "best_resnet18_multiresolution.pth")
    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "internal_metrics.csv", index=False)
    metadata = {
        "seed": SEED, "device": str(DEVICE), "train_resolutions": list(TRAIN_RESOLUTIONS),
        "resolution_sampling": "uniform per training image", "model": "ResNet18",
        "input_size": IMAGE_SIZE, "epochs_max": EPOCHS, "early_stopping": f"validation balanced accuracy, patience {PATIENCE}",
        "threshold_source": "internal validation only", "threshold": threshold,
        "target_domain_used_for_training_or_selection": False,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"device": str(DEVICE), "threshold": threshold, "test": rows[-1]}, indent=2))


if __name__ == "__main__":
    main()
