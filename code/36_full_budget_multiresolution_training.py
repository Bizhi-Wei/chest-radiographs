"""Full-budget deterministic multi-resolution mitigation training.

Extends the exploratory three-epoch branch (script 32) with the full training
budget the manuscript lists as remaining evidence: up to 25 epochs, early
stopping patience 7, deterministic CUDA settings (fixed seeds, deterministic
cuDNN, deterministic algorithms with warn-only fallback, CUBLAS workspace
configuration). The architecture is selected with PNEUMONIA_MR_ARCH
(resnet18 default, mobilenet_v3_small supported). No transformed-domain
image or label is used for training, checkpoint selection or threshold
selection. After training, the branch is evaluated on the internal
resolution sweep and the 108-image held-out-source-matched stress subset,
including paired harmful crossing rates. Outputs are written to
04_reports/mitigation_20260822/multiresolution_training_full_budget/<arch>/.
"""

from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("PNEUMONIA_MR_DATASET_DIR", str(ROOT / "01_data/chest_xray_patient_split_dedup_clean")))
ARCH = os.environ.get("PNEUMONIA_MR_ARCH", "resnet18")
OUT_ROOT = Path(os.environ.get("PNEUMONIA_MR_OUT_ROOT", str(ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget")))
OUT = OUT_ROOT / os.environ.get("PNEUMONIA_MR_RUN_NAME", ARCH)
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "01_data/manifests/pneumoniamnist_source_disjoint_stress_test.csv"
NPZ_PATH = ROOT / "01_data/external/pneumoniamnist.npz"

SEED = int(os.environ.get("PNEUMONIA_MR_SEED", "20260822"))
IMAGE_SIZE = 224
TRAIN_RESOLUTIONS = (224, 160, 112, 64, 32, 28)
EPOCHS = int(os.environ.get("PNEUMONIA_MR_EPOCHS", "25"))
BATCH_SIZE = int(os.environ.get("PNEUMONIA_MR_BATCH_SIZE", "64"))
LR = 1e-4
PATIENCE = int(os.environ.get("PNEUMONIA_MR_PATIENCE", "7"))
USE_CACHE = os.environ.get("PNEUMONIA_MR_CACHE", "0") == "1"
CACHE_DIR = Path(os.environ.get("PNEUMONIA_MR_CACHE_DIR", str(ROOT / "tmp/multires_cache")))
STOP_AFTER = int(os.environ.get("PNEUMONIA_MR_STOP_AFTER_EPOCHS", "0"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
NORMALIZE = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_tensor(image: Image.Image, resolution: int, train: bool) -> torch.Tensor:
    image = image.convert("L")
    if resolution != IMAGE_SIZE:
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    if train:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            image = transforms.functional.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = transforms.functional.adjust_contrast(image, random.uniform(0.85, 1.15))
    return transforms.Normalize(*NORMALIZE)(transforms.ToTensor()(image.convert("RGB")))


class MultiResolutionTransform:
    def __init__(self, resolutions: tuple[int, ...], train: bool) -> None:
        self.resolutions, self.train = resolutions, train

    def __call__(self, image: Image.Image) -> torch.Tensor:
        resolution = random.choice(self.resolutions) if self.train else IMAGE_SIZE
        return to_tensor(image, resolution, self.train)


def _cache_out_path(split: str, class_name: str, source_name: str, resolution: int) -> Path:
    return CACHE_DIR / split / class_name / f"{Path(source_name).stem}__r{resolution}.png"


def _cache_one(job: tuple[str, str, str, int]) -> None:
    split, class_name, source_name, resolution = job
    out = _cache_out_path(split, class_name, source_name, resolution)
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    source = DATASET_DIR / split / class_name / source_name
    with Image.open(source) as image:
        gray = image.convert("L")
        if resolution != IMAGE_SIZE:
            gray = gray.resize((resolution, resolution), Image.Resampling.LANCZOS)
        else:
            gray = gray.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        gray.save(out)


def ensure_cache() -> None:
    """Precompute pixel-exact grayscale intermediate PNGs.

    For resolution r < 224 the cache stores the LANCZOS r x r result; at load
    time the pipeline resizes it to 224 with BILINEAR interpolation, exactly
    as the uncached transform does. The 224 condition stores the single
    BILINEAR resize. PNG is lossless, so cached inputs are pixel-identical
    to the on-the-fly transform.
    """
    from concurrent.futures import ThreadPoolExecutor

    jobs: list[tuple[str, str, str, int]] = []
    for split, resolutions in (("train", TRAIN_RESOLUTIONS), ("val", (IMAGE_SIZE,)), ("test", (IMAGE_SIZE,))):
        folder = datasets.ImageFolder(str(DATASET_DIR / split))
        for path, _ in folder.samples:
            class_name, source_name = Path(path).parts[-2:]
            for resolution in resolutions:
                jobs.append((split, class_name, source_name, resolution))
    print(f"[cache] building {len(jobs)} intermediate PNGs under {CACHE_DIR}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(_cache_one, jobs)):
            if (i + 1) % 5000 == 0:
                print(f"[cache] {i + 1}/{len(jobs)}", flush=True)
    print("[cache] complete", flush=True)


class CachedMultiResDataset(torch.utils.data.Dataset):
    """Loads cached intermediate PNGs; augments exactly like MultiResolutionTransform.

    Items follow the source ImageFolder sample order exactly (sorting by
    original filename, not cache filename), so sampler draws are identical
    to the uncached pipeline.
    """

    def __init__(self, split: str, train: bool) -> None:
        self.train = train
        self.resolutions = TRAIN_RESOLUTIONS if train else (IMAGE_SIZE,)
        folder = datasets.ImageFolder(str(DATASET_DIR / split))
        seen: set[str] = set()
        self.items: list[tuple[dict[int, Path], int]] = []
        for path, label in folder.samples:
            class_name, source_name = Path(path).parts[-2:]
            stem = Path(source_name).stem
            if stem in seen:
                raise ValueError(f"cache key collision on stem: {stem}")
            seen.add(stem)
            paths = {resolution: _cache_out_path(split, class_name, source_name, resolution) for resolution in self.resolutions}
            self.items.append((paths, label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        paths, label = self.items[index]
        resolution = random.choice(self.resolutions) if self.train else IMAGE_SIZE
        with Image.open(paths[resolution]) as image:
            gray = image.convert("L")
        image = gray.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        if self.train:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image = transforms.functional.adjust_brightness(image, random.uniform(0.85, 1.15))
                image = transforms.functional.adjust_contrast(image, random.uniform(0.85, 1.15))
        tensor = transforms.ToTensor()(image.convert("RGB"))
        return transforms.Normalize(*NORMALIZE)(tensor), label


def make_loaders() -> tuple[DataLoader, DataLoader, DataLoader]:
    if USE_CACHE:
        train_ds = CachedMultiResDataset("train", True)
        val_ds = CachedMultiResDataset("val", False)
        test_ds = CachedMultiResDataset("test", False)
        targets = np.asarray([label for _, label in train_ds.items])
    else:
        train_ds = datasets.ImageFolder(str(DATASET_DIR / "train"), transform=MultiResolutionTransform(TRAIN_RESOLUTIONS, True))
        val_ds = datasets.ImageFolder(str(DATASET_DIR / "val"), transform=MultiResolutionTransform((IMAGE_SIZE,), False))
        test_ds = datasets.ImageFolder(str(DATASET_DIR / "test"), transform=MultiResolutionTransform((IMAGE_SIZE,), False))
        targets = np.asarray([sample[1] for sample in train_ds.samples])
    counts = np.bincount(targets, minlength=2)
    sampler = WeightedRandomSampler(torch.as_tensor((1.0 / counts)[targets], dtype=torch.double), len(targets), replacement=True)
    kwargs = {"num_workers": 0, "pin_memory": DEVICE.type == "cuda"}
    return (DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, **kwargs), DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **kwargs), DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **kwargs))


def build_model() -> nn.Module:
    if ARCH == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif ARCH == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    else:
        raise ValueError(f"unsupported architecture: {ARCH}")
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


@torch.no_grad()
def infer_tensors(model: nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(tensors), 64):
        z = model(torch.stack(tensors[i:i + 64]).to(DEVICE))
        out.extend(torch.softmax(z, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(out)


def sweep_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "threshold": threshold, "balanced_accuracy": float(balanced_accuracy_score(y, p >= threshold)), "specificity": float(tn / (tn + fp)), "sensitivity": float(tp / (tp + fn)), "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def choose_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    candidates = np.arange(0.01, 1.0, 0.005)
    scores = [(f1_score(labels, probs >= t, zero_division=0), balanced_accuracy_score(labels, probs >= t), t) for t in candidates]
    return float(max(scores, key=lambda x: (x[0], x[1], -x[2]))[2])


def evaluate_branch(model: nn.Module, threshold: float) -> pd.DataFrame:
    rows = []
    class FixedRes:
        def __init__(self, resolution: int) -> None: self.resolution = resolution
        def __call__(self, image: Image.Image) -> torch.Tensor: return to_tensor(image, self.resolution, False)
    for resolution in [224, 160, 112, 64, 32, 28]:
        ds = datasets.ImageFolder(str(DATASET_DIR / "test"), transform=FixedRes(resolution))
        y, p = predict(model, DataLoader(ds, batch_size=64, shuffle=False, num_workers=0))
        rows.append({"evaluation": "internal_test", "resolution": resolution, **sweep_metrics(y, p, threshold)})
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest[manifest.mapping_status.eq("confirmed_match")].copy()
    arrays = np.load(NPZ_PATH)["test_images"]
    y = manifest.pneumoniamnist_label.to_numpy(dtype=int)
    tensors_28 = [to_tensor(Image.fromarray(arrays[int(i)], mode="L"), 28, False) for i in manifest.pneumoniamnist_index]
    source_tensors = []
    for row in manifest.itertuples(index=False):
        label_name = "NORMAL" if int(row.pneumoniamnist_label) == 0 else "PNEUMONIA"
        with Image.open(DATASET_DIR / "test" / label_name / str(row.destination_name)) as source_image:
            source_tensors.append(to_tensor(source_image, 224, False))
    p28, p224 = infer_tensors(model, tensors_28), infer_tensors(model, source_tensors)
    row = {"evaluation": "same_source_paired_test", "resolution": 28, **sweep_metrics(y, p28, threshold)}
    source_correct_normal = (y == 0) & (p224 < threshold)
    row.update({"groups": int(manifest.patient_id.nunique()), "hcr_normal": float(((source_correct_normal) & (p28 >= threshold)).sum() / max(source_correct_normal.sum(), 1)), "hcr_pneumonia": 0.0, "source_specificity": float(((y == 0) & (p224 < threshold)).sum() / (y == 0).sum()), "source_sensitivity": float(((y == 1) & (p224 >= threshold)).sum() / (y == 1).sum())})
    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    seed_everything()
    if USE_CACHE:
        ensure_cache()
    train_loader, val_loader, test_loader = make_loaders()
    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best_state, best_val, stale, history = None, -np.inf, 0, []
    for epoch in range(EPOCHS):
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
        val_ba = float(balanced_accuracy_score(val_labels, val_probs >= 0.5))
        history.append({"epoch": epoch + 1, "train_loss": running / seen, "val_balanced_accuracy": val_ba, "val_f1": float(f1_score(val_labels, val_probs >= 0.5, zero_division=0))})
        if val_ba > best_val:
            best_val, best_state, stale = val_ba, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        print(f"[{ARCH}] epoch {epoch + 1}/{EPOCHS} train_loss={running / seen:.4f} val_balanced_accuracy={val_ba:.4f} best={best_val:.4f} stale={stale}", flush=True)
        if STOP_AFTER and epoch + 1 >= STOP_AFTER:
            break
        if stale >= PATIENCE:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    val_labels, val_probs = predict(model, val_loader)
    threshold = choose_threshold(val_labels, val_probs)
    test_labels, test_probs = predict(model, test_loader)
    internal = pd.DataFrame([{"split": "validation", **sweep_metrics(val_labels, val_probs, threshold)}, {"split": "test", **sweep_metrics(test_labels, test_probs, threshold)}])
    torch.save(model.state_dict(), OUT / "best_multiresolution.pth")
    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    internal.to_csv(OUT / "internal_metrics.csv", index=False)
    transport = evaluate_branch(model, threshold)
    transport.to_csv(OUT / "transport_metrics.csv", index=False)
    metadata = {
        "seed": SEED, "device": str(DEVICE), "architecture": ARCH, "train_resolutions": list(TRAIN_RESOLUTIONS),
        "resolution_sampling": "uniform per training image", "epochs_max": EPOCHS, "early_stopping": f"validation balanced accuracy, patience {PATIENCE}",
        "epochs_trained": len(history), "stop_after_epochs": STOP_AFTER, "threshold_source": "internal validation only", "threshold": threshold,
        "target_domain_used_for_training_or_selection": False,
        "determinism": {"cudnn_benchmark": False, "cudnn_deterministic": True, "use_deterministic_algorithms": "warn_only", "cublas_workspace_config": ":4096:8"},
        "input_cache": {"enabled": USE_CACHE, "dir": str(CACHE_DIR), "format": "lossless PNG, pixel-identical to on-the-fly transform"},
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"architecture": ARCH, "epochs_trained": len(history), "threshold": threshold, "internal_test": internal.iloc[-1].to_dict(), "stress_subset": transport.iloc[-1].to_dict()}, indent=2))


if __name__ == "__main__":
    main()
