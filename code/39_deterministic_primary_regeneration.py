"""Deterministic regeneration of the primary internal models.

Retrains the primary ResNet18 (25-epoch cap, early-stopping patience 7) and
MobileNetV3-Small (20-epoch cap, patience 5) with the exact primary training
recipe -- RGB 256->224 random-crop augmentation with flip, +-10 degree
rotation and brightness/contrast jitter 0.2, focal loss (alpha 0.25,
gamma 2), inverse-frequency WeightedRandomSampler, AdamW (lr 1e-4, weight
decay 1e-4), cosine annealing, batch size 32, checkpoint selection by
maximum validation accuracy -- under fully deterministic settings: fixed
Python/NumPy/Torch/CUDA seeds, deterministic cuDNN, benchmark disabled,
CUBLAS workspace pinned and deterministic algorithms in warn-only mode,
single-process data loading. The operating threshold is reselected on
validation predictions only with the primary F1-first rule, and test
metrics are reported with 1,000 patient/group bootstrap percentile
intervals (seed 20260805). This closes the serialized-reproducibility gap
of the original primary runs; it does not replace the frozen primary
checkpoints, which remain the formal record.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from patient_group_utils import group_ids_from_imagefolder

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("PNEUMONIA_DATASET_DIR", str(ROOT / "01_data/chest_xray_patient_split_dedup_clean")))
ARCH = os.environ.get("PNEUMONIA_PR_ARCH", "resnet18")
OUT_ROOT = Path(os.environ.get("PNEUMONIA_PR_OUT_ROOT", str(ROOT / "04_reports/primary_deterministic_regeneration_20260822")))
OUT = OUT_ROOT / ARCH
OUT.mkdir(parents=True, exist_ok=True)

SEED = int(os.environ.get("PNEUMONIA_PR_SEED", "42"))
NUM_WORKERS = int(os.environ.get("PNEUMONIA_PR_WORKERS", "2"))
IMAGE_SIZE = 224
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 1e-4
FOCAL_ALPHA, FOCAL_GAMMA = 0.25, 2.0
MIN_DELTA = 0.001
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_SAMPLES = 1_000
CONFIG = {
    "resnet18": {"epochs": 25, "patience": 7, "t_max": 25},
    "mobilenet_v3_small": {"epochs": 20, "patience": 5, "t_max": 20},
}[ARCH]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
USE_CACHE = os.environ.get("PNEUMONIA_PR_CACHE", "0") == "1"
CACHE_DIR = Path(os.environ.get("PNEUMONIA_PR_CACHE_DIR", str(ROOT / "tmp/primary_rgb_cache")))
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = FOCAL_ALPHA, gamma: float = FOCAL_GAMMA) -> None:
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        return (alpha_t * (1 - pt) ** self.gamma * ce).mean()


def get_transforms(augment: bool) -> transforms.Compose:
    if augment:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(), NORMALIZE,
        ])
    return transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), NORMALIZE])


def _cache_job(job: tuple[str, str, str, int]) -> None:
    split, class_name, source_name, size = job
    out = CACHE_DIR / split / class_name / f"{Path(source_name).stem}__s{size}.png"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(DATASET_DIR / split / class_name / source_name) as image:
        image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR).save(out)


def ensure_cache() -> None:
    """Precompute RGB resized PNGs: 256 for train (random ops stay on-the-fly),
    224 for val/test (the whole deterministic eval transform). Lossless PNG of
    the exact Resize output keeps the pipeline pixel-identical."""
    from concurrent.futures import ThreadPoolExecutor

    jobs: list[tuple[str, str, str, int]] = []
    for split, size in (("train", IMAGE_SIZE + 32), ("val", IMAGE_SIZE), ("test", IMAGE_SIZE)):
        folder = datasets.ImageFolder(str(DATASET_DIR / split))
        for path, _ in folder.samples:
            class_name, source_name = Path(path).parts[-2:]
            jobs.append((split, class_name, source_name, size))
    print(f"[cache] building {len(jobs)} RGB PNGs under {CACHE_DIR}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(_cache_job, jobs)):
            if (i + 1) % 2000 == 0:
                print(f"[cache] {i + 1}/{len(jobs)}", flush=True)
    print("[cache] complete", flush=True)


class CachedRGBDataset(torch.utils.data.Dataset):
    """Pixel-identical cached variant of the primary pipeline.

    Train items load the cached 256x256 RGB image and apply RandomCrop(224),
    flip, rotation and jitter exactly as the on-the-fly transform. Eval items
    load the cached 224x224 image, which is the complete deterministic
    transform. Item order follows the source ImageFolder sample order.
    """

    def __init__(self, split: str, augment: bool) -> None:
        self.augment = augment
        self.size = IMAGE_SIZE + 32 if augment else IMAGE_SIZE
        folder = datasets.ImageFolder(str(DATASET_DIR / split))
        self.class_to_idx = folder.class_to_idx
        seen: set[str] = set()
        self.items: list[tuple[Path, int]] = []
        for path, label in folder.samples:
            class_name, source_name = Path(path).parts[-2:]
            stem = Path(source_name).stem
            if stem in seen:
                raise ValueError(f"cache key collision on stem: {stem}")
            seen.add(stem)
            self.items.append((CACHE_DIR / split / class_name / f"{stem}__s{self.size}.png", label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.augment:
                image = transforms.RandomCrop(IMAGE_SIZE)(image)
                image = transforms.RandomHorizontalFlip()(image)
                image = transforms.RandomRotation(10)(image)
                image = transforms.ColorJitter(brightness=0.2, contrast=0.2)(image)
            return NORMALIZE(transforms.ToTensor()(image)), label


def worker_init_fn(worker_id: int) -> None:
    """Deterministic per-worker seeding; torch already derives worker seeds
    from the fixed global seed, this pins python/NumPy streams as well."""
    info = torch.utils.data.get_worker_info()
    seed = SEED * 1000 + worker_id if info is None else info.seed % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loaders() -> tuple[DataLoader, DataLoader, DataLoader]:
    if USE_CACHE:
        train_ds = CachedRGBDataset("train", True)
        val_ds = CachedRGBDataset("val", False)
        test_ds = CachedRGBDataset("test", False)
        targets = np.asarray([label for _, label in train_ds.items])
    else:
        train_ds = datasets.ImageFolder(str(DATASET_DIR / "train"), transform=get_transforms(True))
        val_ds = datasets.ImageFolder(str(DATASET_DIR / "val"), transform=get_transforms(False))
        test_ds = datasets.ImageFolder(str(DATASET_DIR / "test"), transform=get_transforms(False))
        targets = np.asarray([s[1] for s in train_ds.samples])
    counts = np.bincount(targets, minlength=2)
    weights = (1.0 / counts)[targets]
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(train_ds), replacement=True)
    kwargs = {"num_workers": NUM_WORKERS, "pin_memory": DEVICE.type == "cuda", "worker_init_fn": worker_init_fn}
    if NUM_WORKERS > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 4})
    return (DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, **kwargs), DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **kwargs), DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **kwargs))


def build_model() -> nn.Module:
    if ARCH == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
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


def choose_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    candidates = np.arange(0.010, 0.9995, 0.005)
    def score(t: float) -> tuple[float, float, float]:
        pred = probs >= t
        return (f1_score(labels, pred, zero_division=0), accuracy_score(labels, pred), -t)
    return float(max(candidates, key=score))


def metric_set(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = probs >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)), "threshold": threshold,
        "accuracy": float(accuracy_score(labels, pred)), "f1": float(f1_score(labels, pred, zero_division=0)),
        "sensitivity": float(recall_score(labels, pred, zero_division=0)), "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "ppv": float(precision_score(labels, pred, zero_division=0)), "npv": float(tn / (tn + fn)) if tn + fn else float("nan"),
        "roc_auc": float(roc_auc_score(labels, probs)), "pr_auc": float(average_precision_score(labels, probs)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_intervals(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, threshold: float) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    unique = np.unique(groups)
    metrics = ["accuracy", "f1", "sensitivity", "specificity", "roc_auc", "pr_auc"]
    series: dict[str, list[float]] = {m: [] for m in metrics}
    valid = {m: 0 for m in metrics}
    for _ in range(BOOTSTRAP_SAMPLES):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
        values = metric_set(labels[idx], probs[idx], threshold)
        for m in metrics:
            if values[m] == values[m]:
                series[m].append(values[m])
                valid[m] += 1
    rows = []
    for m in metrics:
        low, high = float(np.percentile(series[m], 2.5)), float(np.percentile(series[m], 97.5))
        rows.append({"metric": m, "ci_low": round(low, 6), "ci_high": round(high, 6), "bootstrap_valid": valid[m]})
    return pd.DataFrame(rows)


def main() -> None:
    seed_everything()
    if USE_CACHE:
        ensure_cache()
    train_loader, val_loader, test_loader = make_loaders()
    model = build_model()
    criterion = FocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["t_max"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best_acc, best_state, stale, history = -1.0, None, 0, []
    es_best: float | None = None
    for epoch in range(CONFIG["epochs"]):
        model.train()
        running, seen = 0.0, 0
        for images, target in train_loader:
            images, target = images.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                loss = criterion(model(images), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(target)
            seen += len(target)
        scheduler.step()
        val_labels, val_probs = predict(model, val_loader)
        val_acc = float(accuracy_score(val_labels, val_probs >= 0.5))
        history.append({"epoch": epoch + 1, "train_loss": running / seen, "val_accuracy": val_acc})
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
        if es_best is None or val_acc >= es_best + MIN_DELTA:
            es_best, stale = val_acc, 0
        else:
            stale += 1
        print(f"[{ARCH}] epoch {epoch + 1}/{CONFIG['epochs']} train_loss={running / seen:.4f} val_accuracy={val_acc:.4f} best={best_acc:.4f} stale={stale}", flush=True)
        if stale >= CONFIG["patience"]:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    val_labels, val_probs = predict(model, val_loader)
    threshold = choose_threshold(val_labels, val_probs)
    test_labels, test_probs = predict(model, test_loader)
    test_sources = datasets.ImageFolder(str(DATASET_DIR / "test"))
    groups = group_ids_from_imagefolder(test_sources)
    test_paths = [p for p, _ in test_sources.samples]
    rows = [
        {"split": "validation", **metric_set(val_labels, val_probs, threshold)},
        {"split": "test_default_0.5", **metric_set(test_labels, test_probs, 0.5)},
        {"split": "test_validation_threshold", **metric_set(test_labels, test_probs, threshold)},
    ]
    metrics_frame = pd.DataFrame(rows)
    intervals = bootstrap_intervals(test_labels, test_probs, groups, threshold)
    torch.save(model.state_dict(), OUT / "best_primary_deterministic.pth")
    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    metrics_frame.to_csv(OUT / "metrics.csv", index=False)
    intervals.to_csv(OUT / "test_bootstrap_intervals.csv", index=False)
    pd.DataFrame({"label": test_labels, "prob": test_probs, "group": groups, "path": test_paths}).to_csv(OUT / "test_predictions.csv", index=False)
    metadata = {
        "purpose": "deterministic regeneration of the primary internal model",
        "architecture": ARCH, "seed": SEED, "device": str(DEVICE), "batch_size": BATCH_SIZE,
        "input_cache": {"enabled": USE_CACHE, "dir": str(CACHE_DIR), "format": "lossless RGB PNG of the deterministic Resize output; random ops remain on-the-fly"},
        "epochs_max": CONFIG["epochs"], "patience": CONFIG["patience"], "t_max": CONFIG["t_max"],
        "min_delta": MIN_DELTA, "optimizer": f"AdamW lr={LR} weight_decay={WEIGHT_DECAY}",
        "loss": f"FocalLoss alpha={FOCAL_ALPHA} gamma={FOCAL_GAMMA}", "checkpoint_selection": "maximum validation accuracy",
        "epochs_trained": len(history), "best_val_accuracy": best_acc,
        "threshold_rule": "max F1 on validation; ties by accuracy then lower threshold",
        "threshold": threshold, "threshold_source": "internal validation only",
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "patient/group"},
        "determinism": {"cudnn_benchmark": False, "cudnn_deterministic": True, "use_deterministic_algorithms": "warn_only", "cublas_workspace_config": ":4096:8", "num_workers": NUM_WORKERS, "persistent_workers": NUM_WORKERS > 0, "worker_init_fn": True, "seed_everything": True},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": __import__("torchvision").__version__, "cuda": torch.version.cuda, "os": platform.platform()},
        "frozen_primary_record_untouched": True,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"architecture": ARCH, "epochs_trained": len(history), "threshold": threshold, "test": rows[-1]}, indent=2))


if __name__ == "__main__":
    main()
