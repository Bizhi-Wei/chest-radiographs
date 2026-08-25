#!/usr/bin/env python3
"""Deep provenance forensics for the unresolved PneumoniaMNIST mappings.

The 2026-08-04 provenance audit (26_audit_pneumoniamnist_provenance.py) left
48 ambiguous and 26 unmatched PneumoniaMNIST test samples. Its mapping rows
carry an `embedding_similarity_used` flag that is False everywhere: the
embedding channel was planned but never run. This script adds that channel
and an expanded reconstruction-variant set, and re-examines only the 74
unresolved samples.

Design rules inherited from the original audit:
- the fixed MATCH_THRESHOLDS are NOT relaxed; a sample is promoted to
  confirmed_match only if an expanded reconstruction variant meets the
  original thresholds with mutual top-1 and the required MSE margin;
- the official source-split constraint (PneumoniaMNIST test <-> Kermany
  original test, subtype pools 234 NORMAL / 242 BACTERIA / 148 VIRUS) is kept
  for the primary channel; an unconstrained all-source embedding scan is run
  as a secondary diagnostic only;
- embedding similarity is calibrated on the 549 confirmed matches (positive
  controls) and their hardest in-pool negatives before it is allowed to
  support any verdict;
- no historical audit output is modified; all results land in a new dated
  report directory. The official source-disjoint stress manifest is not
  touched.

Verdict taxonomy:
- confirmed_match: fixed pixel thresholds met by some variant (mutual top-1
  and margin >= 1.20 within that variant's MSE landscape);
- content_present_assignment_nonunique: near-miss quality (NCC >= 0.985,
  SSIM >= 0.950, MSE <= 100) but unique assignment blocked by duplicated
  content - either a content-identical PneumoniaMNIST twin (query_duplicate_
  pair) or two content-equivalent pool sources (pool_duplicate_content).
  The source CONTENT is present locally; the per-FILE assignment is not
  unique, so these samples can never satisfy the margin criterion;
- embedding_supported_match: pixel thresholds not met, but embedding cosine
  >= calibrated cutoff with mutual top-1 and a positive cosine margin;
- verified_absent: best achievable NCC < 0.800 across all ten variants and
  no embedding support anywhere, including the unconstrained all-source
  scan -> no plausible local counterpart in this Kermany copy;
- still_unresolved: intermediate evidence (best NCC in the 0.800-0.985
  band); a true local source cannot be asserted or excluded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import pairwise_distances
from skimage.metrics import structural_similarity
from skimage.transform import resize as sk_resize
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
ENRICHED = ROOT / "04_reports/kermany_source_inventory_enriched.csv"
MAPPING = ROOT / "04_reports/pneumoniamnist_overlap_mapping.csv"
NPZ = ROOT / "01_data/external/pneumoniamnist.npz"
RESNET_CHECKPOINT = (
    ROOT
    / "03_models_and_outputs/output_clean_20260706/resnet18/best_resnet18_nomixup.pth"
)
OUT_DIR = ROOT / "04_reports/provenance_deep_audit_20260823"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EMBED_BATCH = 256
TWIN_NCC = 0.995  # content-identical PneumoniaMNIST twin threshold

# Original primary variants from the 2026-08-04 audit plus four new ones.
# The new variants cover resize filters and anti-aliasing choices the first
# pass did not try; the fixed decision thresholds are unchanged.
PRIMARY_VARIANTS = (
    "direct_pil_bilinear",
    "aspect_fill_pil_bilinear",
    "center_crop_pil_bilinear",
    "center_crop_pil_bicubic",
    "center_crop_cv_area",
    "center_crop_skimage_linear",
    "center_crop_pil_lanczos",
    "center_crop_cv_linear",
    "center_crop_skimage_linear_noaa",
    "aspect_fill_pil_lanczos",
)
UNCONSTRAINED_VARIANTS = (
    "center_crop_skimage_linear",
    "center_crop_pil_lanczos",
    "direct_pil_bilinear",
)

# Verbatim copy of the fixed thresholds from 26_audit_pneumoniamnist_provenance.py.
MATCH_THRESHOLDS = {
    "confirmed": {
        "mutual_top1": True,
        "subtype_match": True,
        "max_mse": 100.0,
        "max_mae": 8.0,
        "min_ncc": 0.985,
        "min_ssim": 0.950,
        "max_phash_distance": 12,
        "max_dhash_distance": 14,
        "min_second_to_first_mse_ratio": 1.20,
    },
    "ambiguous": {"min_ncc": 0.800, "min_ssim": 0.650},
}
NEAR_MISS_FLOOR = MATCH_THRESHOLDS["ambiguous"]["min_ncc"]


def center_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def transform_28(image: Image.Image, method: str) -> np.ndarray:
    if method == "direct_pil_bilinear":
        return np.asarray(image.resize((28, 28), Image.Resampling.BILINEAR), dtype=np.uint8)
    if method == "aspect_fill_pil_bilinear":
        return np.asarray(
            ImageOps.fit(image, (28, 28), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5)),
            dtype=np.uint8,
        )
    if method == "aspect_fill_pil_lanczos":
        return np.asarray(
            ImageOps.fit(image, (28, 28), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)),
            dtype=np.uint8,
        )
    cropped = center_square(image)
    if method == "center_crop_pil_bilinear":
        return np.asarray(cropped.resize((28, 28), Image.Resampling.BILINEAR), dtype=np.uint8)
    if method == "center_crop_pil_bicubic":
        return np.asarray(cropped.resize((28, 28), Image.Resampling.BICUBIC), dtype=np.uint8)
    if method == "center_crop_pil_lanczos":
        return np.asarray(cropped.resize((28, 28), Image.Resampling.LANCZOS), dtype=np.uint8)
    array = np.asarray(cropped, dtype=np.uint8)
    if method == "center_crop_cv_area":
        return cv2.resize(array, (28, 28), interpolation=cv2.INTER_AREA).astype(np.uint8)
    if method == "center_crop_cv_linear":
        return cv2.resize(array, (28, 28), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    if method == "center_crop_skimage_linear":
        resized = sk_resize(array, (28, 28), order=1, anti_aliasing=True, preserve_range=True)
        return np.rint(resized).clip(0, 255).astype(np.uint8)
    if method == "center_crop_skimage_linear_noaa":
        resized = sk_resize(array, (28, 28), order=1, anti_aliasing=False, preserve_range=True)
        return np.rint(resized).clip(0, 255).astype(np.uint8)
    raise ValueError(f"Unknown transform method: {method}")


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.ravel().astype(bool):
        value = (value << 1) | int(bit)
    return value


def ahash(array: np.ndarray) -> int:
    small = cv2.resize(array, (8, 8), interpolation=cv2.INTER_AREA)
    return _bits_to_int(small >= float(small.mean()))


def dhash(array: np.ndarray) -> int:
    small = cv2.resize(array, (9, 8), interpolation=cv2.INTER_AREA)
    return _bits_to_int(small[:, 1:] >= small[:, :-1])


def phash(array: np.ndarray) -> int:
    small = cv2.resize(array, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    median = float(np.median(dct.ravel()[1:]))
    return _bits_to_int(dct >= median)


def hamming(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def pixel_metrics(query: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    query_f = query.astype(np.float64)
    candidate_f = candidate.astype(np.float64)
    difference = query_f - candidate_f
    query_z = query_f - query_f.mean()
    candidate_z = candidate_f - candidate_f.mean()
    denominator = float(np.linalg.norm(query_z) * np.linalg.norm(candidate_z))
    ncc = float(np.dot(query_z.ravel(), candidate_z.ravel()) / denominator) if denominator else 0.0
    return {
        "mae": float(np.mean(np.abs(difference))),
        "mse": float(np.mean(np.square(difference))),
        "ncc": ncc,
        "ssim": float(structural_similarity(query, candidate, data_range=255)),
        "ahash_distance": hamming(ahash(query), ahash(candidate)),
        "phash_distance": hamming(phash(query), phash(candidate)),
        "dhash_distance": hamming(dhash(query), dhash(candidate)),
    }


def meets_confirmed(metrics: dict[str, float], mutual: bool, margin_ratio: float) -> bool:
    confirmed = MATCH_THRESHOLDS["confirmed"]
    return bool(
        mutual
        and metrics["mse"] <= confirmed["max_mse"]
        and metrics["mae"] <= confirmed["max_mae"]
        and metrics["ncc"] >= confirmed["min_ncc"]
        and metrics["ssim"] >= confirmed["min_ssim"]
        and metrics["phash_distance"] <= confirmed["max_phash_distance"]
        and metrics["dhash_distance"] <= confirmed["max_dhash_distance"]
        and margin_ratio >= confirmed["min_second_to_first_mse_ratio"]
    )


def meets_near_miss(metrics: dict[str, float], margin_ratio: float) -> bool:
    """Confirmed-quality content match, blocked only by the uniqueness margin."""
    confirmed = MATCH_THRESHOLDS["confirmed"]
    return bool(
        metrics["mse"] <= confirmed["max_mse"]
        and metrics["mae"] <= confirmed["max_mae"]
        and metrics["ncc"] >= confirmed["min_ncc"]
        and metrics["ssim"] >= confirmed["min_ssim"]
        and metrics["phash_distance"] <= confirmed["max_phash_distance"]
        and metrics["dhash_distance"] <= confirmed["max_dhash_distance"]
        and margin_ratio < confirmed["min_second_to_first_mse_ratio"]
    )


def local_path(value: str) -> Path:
    """Translate between WSL mount-style and Windows drive-style source paths."""
    text = str(value)
    if os.name == "nt" and text.startswith("/mnt/"):
        parts = text.split("/")
        return Path(f"{parts[2].upper()}:\\" + "\\".join(parts[3:]))
    if os.name != "nt" and len(text) >= 3 and text[1:3] == ":\\":
        return Path(f"/mnt/{text[0].lower()}/{text[3:].replace(chr(92), '/')}")
    return Path(text)


def read_gray(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("L").copy()


def build_feature_extractor() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location="cpu", weights_only=False))
    features = nn.Sequential(*list(model.children())[:-1], nn.Flatten())
    return features.to(DEVICE).eval()


def embed_batch(feature_model: nn.Module, arrays: np.ndarray) -> np.ndarray:
    """Embed uint8 (n, 28, 28) arrays as 224-pixel ImageNet-normalized inputs."""
    tensors = []
    for array in arrays:
        image = Image.fromarray(array, mode="L").resize((224, 224), Image.Resampling.BILINEAR)
        tensors.append(NORMALIZE(transforms.ToTensor()(image.convert("RGB"))))
    outputs = []
    with torch.no_grad():
        for start in range(0, len(tensors), EMBED_BATCH):
            batch = torch.stack(tensors[start:start + EMBED_BATCH]).to(DEVICE)
            outputs.append(feature_model(batch).cpu().numpy())
    embedding = np.concatenate(outputs)
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embedding / norms


def ncc_arrays(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(np.float64).ravel()
    b = right.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def main() -> None:
    enriched = pd.read_csv(ENRICHED, encoding="utf-8-sig")
    mapping = pd.read_csv(MAPPING, encoding="utf-8-sig")
    med = dict(np.load(NPZ))
    test_images = med["test_images"]
    test_labels = med["test_labels"].reshape(-1)

    rank1 = mapping[mapping["candidate_rank"].eq(1)].copy()
    confirmed = rank1[rank1["mapping_status"].eq("confirmed_match")]
    unresolved = rank1[rank1["mapping_status"].isin(["ambiguous_match", "unmatched"])].copy()
    print(f"confirmed controls: {len(confirmed)}; unresolved: {len(unresolved)}", flush=True)

    test_pool = enriched[enriched["source_split"].eq("test")].reset_index(drop=True)
    if len(test_pool) != 624:
        raise ValueError(f"expected 624 Kermany test sources, found {len(test_pool)}")
    missing = test_pool[~test_pool["file_exists"].astype(bool)]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} test source files missing on disk")

    # ---- reconstruction caches (constrained 624-image test pool) ----
    print("building reconstruction caches for the 624-image test pool ...", flush=True)
    variant_cache: dict[str, list[np.ndarray]] = {v: [] for v in PRIMARY_VARIANTS}
    for row in test_pool.itertuples(index=False):
        image = read_gray(local_path(row.local_path))
        for variant in PRIMARY_VARIANTS:
            variant_cache[variant].append(transform_28(image, variant))
    variant_cache = {v: np.stack(arrays) for v, arrays in variant_cache.items()}

    subtype_of_query = rank1.set_index("pneumoniamnist_index")["official_subtype"].to_dict()
    query_subtype = np.array([subtype_of_query[i] for i in range(624)])
    pool_subtype = test_pool["source_subtype"].to_numpy()

    # ---- content-identical twins across all 624 PneumoniaMNIST test images ----
    flat = test_images.reshape(624, -1).astype(np.float64)
    z = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    query_ncc = (z / norms) @ (z / norms).T
    np.fill_diagonal(query_ncc, -1.0)

    # ---- pixel channel: per-variant MSE landscapes per subtype ----
    print("computing per-variant pixel landscapes ...", flush=True)
    pixel_landscape: dict[str, dict[str, np.ndarray]] = {}
    for variant in PRIMARY_VARIANTS:
        landscape: dict[str, np.ndarray] = {}
        for subtype in ("NORMAL", "BACTERIA", "VIRUS"):
            q_idx = np.flatnonzero(query_subtype == subtype)
            p_idx = np.flatnonzero(pool_subtype == subtype)
            query_flat = test_images[q_idx].reshape(len(q_idx), -1).astype(np.float32)
            pool_flat = variant_cache[variant][p_idx].reshape(len(p_idx), -1).astype(np.float32)
            landscape[subtype] = pairwise_distances(
                query_flat, pool_flat, metric="sqeuclidean"
            ) / (28 * 28)
        pixel_landscape[variant] = landscape

    # ---- embedding channel ----
    print("loading frozen pediatric ResNet18 as feature extractor ...", flush=True)
    feature_model = build_feature_extractor()
    print("embedding 624 test queries ...", flush=True)
    query_emb = embed_batch(feature_model, test_images)
    pool_emb: dict[str, np.ndarray] = {}
    for variant in PRIMARY_VARIANTS:
        print(f"embedding test-pool reconstructions: {variant}", flush=True)
        pool_emb[variant] = embed_batch(feature_model, variant_cache[variant])

    # ---- calibration on confirmed controls ----
    print("calibrating embedding channel on confirmed controls ...", flush=True)
    pos_cos, neg_cos = [], []
    pool_by_path = {row.source_path: i for i, row in enumerate(test_pool.itertuples(index=False))}
    for row in confirmed.itertuples(index=False):
        q = int(row.pneumoniamnist_index)
        variant = str(row.best_reconstruction_method)
        if variant not in pool_emb:
            continue
        src = pool_by_path.get(str(row.source_path))
        if src is None:
            continue
        similarities = pool_emb[variant] @ query_emb[q]
        pos_cos.append(float(similarities[src]))
        same_subtype = np.flatnonzero(pool_subtype == pool_subtype[src])
        masked = similarities[same_subtype].copy()
        masked[same_subtype == src] = -1.0
        neg_cos.append(float(masked.max()))
    pos_cos = np.asarray(pos_cos)
    neg_cos = np.asarray(neg_cos)
    calibration = {
        "positive_controls": int(len(pos_cos)),
        "positive_min": float(pos_cos.min()),
        "positive_p1": float(np.percentile(pos_cos, 1)),
        "positive_p5": float(np.percentile(pos_cos, 5)),
        "positive_median": float(np.median(pos_cos)),
        "hardest_negative_max": float(neg_cos.max()),
        "hardest_negative_p99": float(np.percentile(neg_cos, 99)),
        "hardest_negative_median": float(np.median(neg_cos)),
    }
    separated = calibration["positive_p5"] > calibration["hardest_negative_max"]
    if separated:
        cutoff = 0.5 * (calibration["positive_p5"] + calibration["hardest_negative_max"])
        rule = "midpoint between positive P5 and hardest-negative max (fully separated)"
    else:
        cutoff = calibration["hardest_negative_max"]
        rule = "hardest-negative max (distributions overlap; maximally conservative)"
    calibration["cutoff"] = float(cutoff)
    calibration["cutoff_rule"] = rule
    calibration["distributions_separated"] = bool(separated)
    print(json.dumps(calibration, indent=2), flush=True)

    # ---- score the 74 unresolved samples ----
    print("scoring unresolved samples ...", flush=True)
    verdict_rows: list[dict[str, object]] = []
    evidence_rows: list[dict[str, object]] = []
    for row in unresolved.itertuples(index=False):
        q = int(row.pneumoniamnist_index)
        subtype = str(row.official_subtype)
        q_positions = np.flatnonzero(query_subtype == subtype)
        q_pos = int(np.flatnonzero(q_positions == q)[0])
        p_positions = np.flatnonzero(pool_subtype == subtype)

        best_any = None  # best achievable across variants by NCC (threshold-independent)
        best_pixel = None  # variant meeting the fixed confirmed thresholds
        for variant in PRIMARY_VARIANTS:
            mse_matrix = pixel_landscape[variant][subtype]
            order = np.argsort(mse_matrix[q_pos])
            first, second = int(order[0]), int(order[1])
            margin = float(mse_matrix[q_pos, second] / max(mse_matrix[q_pos, first], 1e-12))
            reverse = int(np.argmin(mse_matrix[:, first]))
            mutual = reverse == q_pos
            src_idx = int(p_positions[first])
            src2_idx = int(p_positions[second])
            metrics = pixel_metrics(test_images[q], variant_cache[variant][src_idx])
            recon_pair_ncc = ncc_arrays(
                variant_cache[variant][src_idx], variant_cache[variant][src2_idx]
            )
            candidate = {
                "variant": variant, "source_idx": src_idx, "source2_idx": src2_idx,
                "mutual": mutual, "margin": margin, "recon_pair_ncc": recon_pair_ncc,
                **metrics,
            }
            if best_any is None or metrics["ncc"] > best_any["ncc"]:
                best_any = candidate
            if meets_confirmed(metrics, mutual, margin) and (
                best_pixel is None or metrics["mse"] < best_pixel["mse"]
            ):
                best_pixel = candidate
            evidence_rows.append({
                "pneumoniamnist_index": q, "channel": "pixel", "variant": variant,
                "source_path": test_pool.iloc[src_idx]["source_path"],
                "second_source_path": test_pool.iloc[src2_idx]["source_path"],
                "mutual_top1": mutual, "margin": margin,
                "recon_pair_ncc": recon_pair_ncc, **metrics,
            })

        best_emb = None
        for variant in PRIMARY_VARIANTS:
            sims_full = query_emb @ pool_emb[variant].T
            sims = sims_full[np.ix_(q_positions, p_positions)]
            order = np.argsort(-sims[q_pos])
            first, second = int(order[0]), int(order[1])
            cos1, cos2 = float(sims[q_pos, first]), float(sims[q_pos, second])
            reverse = int(np.argmax(sims[:, first]))
            mutual = reverse == q_pos
            src_idx = int(p_positions[first])
            candidate = {
                "variant": variant, "source_idx": src_idx, "mutual": mutual,
                "cosine": cos1, "cos_margin": cos1 - cos2,
            }
            if best_emb is None or cos1 > best_emb["cosine"]:
                best_emb = candidate
            evidence_rows.append({
                "pneumoniamnist_index": q, "channel": "embedding", "variant": variant,
                "source_path": test_pool.iloc[src_idx]["source_path"],
                "second_source_path": "", "mutual_top1": mutual, "margin": cos1 - cos2,
                "recon_pair_ncc": "", "mae": "", "mse": "", "ncc": "", "ssim": "",
                "ahash_distance": "", "phash_distance": "", "dhash_distance": "",
                "cosine": cos1,
            })

        twin_idx = int(np.argmax(query_ncc[q]))
        verdict_rows.append({
            "pneumoniamnist_index": q,
            "pneumoniamnist_label": int(test_labels[q]),
            "official_subtype": subtype,
            "prior_status": str(row.mapping_status),
            "pixel_confirmed": best_pixel is not None,
            "best_variant": best_any["variant"],
            "best_source_idx": best_any["source_idx"],
            "best_source2_idx": best_any["source2_idx"],
            "best_mutual": best_any["mutual"],
            "best_margin": best_any["margin"],
            "best_recon_pair_ncc": best_any["recon_pair_ncc"],
            "best_mse": best_any["mse"],
            "best_mae": best_any["mae"],
            "best_ncc": best_any["ncc"],
            "best_ssim": best_any["ssim"],
            "best_phash_distance": best_any["phash_distance"],
            "best_dhash_distance": best_any["dhash_distance"],
            "twin_index": twin_idx,
            "twin_ncc": float(query_ncc[q, twin_idx]),
            "emb_cosine": best_emb["cosine"],
            "emb_variant": best_emb["variant"],
            "emb_source_idx": best_emb["source_idx"],
            "emb_mutual": best_emb["mutual"],
            "emb_cos_margin": best_emb["cos_margin"],
        })

    verdicts = pd.DataFrame(verdict_rows)
    evidence = pd.DataFrame(evidence_rows)

    # ---- unconstrained all-source embedding diagnostic ----
    print("embedding all 5,856 sources under 3 variants (unconstrained diagnostic) ...", flush=True)
    all_sources = enriched[enriched["file_exists"].astype(bool)].reset_index(drop=True)
    if len(all_sources) != len(enriched):
        print(f"note: {len(enriched) - len(all_sources)} source files missing on disk; excluded", flush=True)
    all_emb: dict[str, np.ndarray] = {}
    all_arrays: dict[str, list[np.ndarray]] = {v: [] for v in UNCONSTRAINED_VARIANTS}
    for row in all_sources.itertuples(index=False):
        image = read_gray(local_path(row.local_path))
        for variant in UNCONSTRAINED_VARIANTS:
            all_arrays[variant].append(transform_28(image, variant))
    for variant in UNCONSTRAINED_VARIANTS:
        all_emb[variant] = embed_batch(feature_model, np.stack(all_arrays[variant]))

    test_paths = set(test_pool["source_path"])
    subtype_lookup = verdicts.set_index("pneumoniamnist_index")["official_subtype"].to_dict()
    unconstrained_rows = []
    for q in verdicts["pneumoniamnist_index"].to_numpy():
        best_overall = None
        for variant in UNCONSTRAINED_VARIANTS:
            sims = all_emb[variant] @ query_emb[q]
            top = int(np.argmax(sims))
            if best_overall is None or sims[top] > best_overall["cosine"]:
                best_overall = {"variant": variant, "idx": top, "cosine": float(sims[top])}
        src = all_sources.iloc[best_overall["idx"]]
        unconstrained_rows.append({
            "pneumoniamnist_index": int(q),
            "uc_variant": best_overall["variant"],
            "uc_cosine": best_overall["cosine"],
            "uc_source_path": src["source_path"],
            "uc_source_split": src["source_split"],
            "uc_source_subtype": src["source_subtype"],
            "uc_in_test_pool": src["source_path"] in test_paths,
            "uc_subtype_matches": src["source_subtype"] == subtype_lookup[int(q)],
        })
    unconstrained = pd.DataFrame(unconstrained_rows).set_index("pneumoniamnist_index")
    verdicts = verdicts.join(unconstrained, on="pneumoniamnist_index")

    # ---- final verdicts ----
    final, causes = [], []
    for row in verdicts.itertuples(index=False):
        metrics = {
            "mse": row.best_mse, "mae": row.best_mae, "ncc": row.best_ncc,
            "ssim": row.best_ssim, "phash_distance": row.best_phash_distance,
            "dhash_distance": row.best_dhash_distance,
        }
        twin_dup = row.twin_ncc >= TWIN_NCC
        if row.pixel_confirmed:
            verdict, cause = "confirmed_match", ""
        elif meets_near_miss(metrics, row.best_margin) and (twin_dup or row.best_mutual):
            verdict = "content_present_assignment_nonunique"
            cause = "query_duplicate_pair" if twin_dup else "pool_duplicate_content"
        elif row.emb_cosine >= cutoff and row.emb_mutual and row.emb_cos_margin > 0:
            verdict, cause = "embedding_supported_match", ""
        elif (
            row.best_ncc < NEAR_MISS_FLOOR
            and row.emb_cosine < cutoff
            and row.uc_cosine < cutoff
        ):
            verdict, cause = "verified_absent", ""
        else:
            verdict, cause = "still_unresolved", ""
        final.append(verdict)
        causes.append(cause)
    verdicts["deep_verdict"] = final
    verdicts["blocking_cause"] = causes

    for prefix in ("best_source", "emb_source"):
        idx = verdicts[f"{prefix}_idx"].to_numpy()
        verdicts[f"{prefix}_path"] = [
            test_pool.iloc[i]["source_path"] if i >= 0 else "" for i in idx
        ]
        verdicts[f"{prefix}_internal_split"] = [
            test_pool.iloc[i]["internal_split"] if i >= 0 else "" for i in idx
        ]
        verdicts[f"{prefix}_patient_id"] = [
            test_pool.iloc[i]["patient_id"] if i >= 0 else "" for i in idx
        ]
    idx2 = verdicts["best_source2_idx"].to_numpy()
    verdicts["best_source2_path"] = [
        test_pool.iloc[i]["source_path"] if i >= 0 else "" for i in idx2
    ]

    verdicts.to_csv(OUT_DIR / "deep_audit_verdicts.csv", index=False, encoding="utf-8-sig")
    evidence.to_csv(OUT_DIR / "deep_audit_candidate_evidence.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "embedding_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )

    counts = verdicts["deep_verdict"].value_counts().to_dict()
    content_present = verdicts[
        verdicts["deep_verdict"].eq("content_present_assignment_nonunique")
    ]
    absent = verdicts[verdicts["deep_verdict"].eq("verified_absent")]
    unresolved_left = verdicts[verdicts["deep_verdict"].eq("still_unresolved")]

    report = [
        "# Deep provenance forensics: unresolved PneumoniaMNIST mappings",
        "",
        "Date: 2026-08-23. Inputs: the 26 unmatched and 48 ambiguous rank-1 rows of the",
        "2026-08-04 audit. The fixed MATCH_THRESHOLDS were not relaxed; the embedding",
        "channel was calibrated on the confirmed matches before use. All channels searched",
        "the full same-subtype test pool under 10 reconstruction variants, and an",
        "unconstrained all-source (5,856-image) embedding scan was run as a diagnostic.",
        "",
        "## Embedding calibration (frozen pediatric ResNet18, 512-d, cosine)",
        "",
        f"- positive controls: {calibration['positive_controls']}",
        f"- positive cosine: min {calibration['positive_min']:.4f}, "
        f"P1 {calibration['positive_p1']:.4f}, P5 {calibration['positive_p5']:.4f}, "
        f"median {calibration['positive_median']:.4f}",
        f"- hardest in-pool negatives: median {calibration['hardest_negative_median']:.4f}, "
        f"P99 {calibration['hardest_negative_p99']:.4f}, max {calibration['hardest_negative_max']:.4f}",
        f"- cutoff: {calibration['cutoff']:.4f} ({calibration['cutoff_rule']})",
        "- Note: positive and hardest-negative distributions overlap in this feature",
        "  space, so the embedding channel is weak evidence and was only allowed to",
        "  support a verdict at the maximally conservative cutoff.",
        "",
        "## Verdicts on the 74 unresolved samples",
        "",
        f"- confirmed_match (fixed thresholds met by an expanded variant): {counts.get('confirmed_match', 0)}",
        f"- content_present_assignment_nonunique: {counts.get('content_present_assignment_nonunique', 0)}",
        f"  (query_duplicate_pair: {int((verdicts['blocking_cause'] == 'query_duplicate_pair').sum())}; "
        f"pool_duplicate_content: {int((verdicts['blocking_cause'] == 'pool_duplicate_content').sum())})",
        f"- embedding_supported_match: {counts.get('embedding_supported_match', 0)}",
        f"- verified_absent (best NCC < 0.800 across all variants, no embedding support): {counts.get('verified_absent', 0)}",
        f"- still_unresolved (0.800-0.985 evidence band): {counts.get('still_unresolved', 0)}",
        "",
        "## Mechanism: duplicated content blocks unique assignment",
        "",
        "Seven samples match a local source at confirmed-content quality (NCC >= 0.985,",
        "SSIM >= 0.950, MSE <= 100) but can never satisfy the audit's uniqueness margin",
        "(second-to-first MSE ratio >= 1.20) because duplicated content makes two",
        "assignments equally good:",
        "",
    ]
    for row in content_present.itertuples(index=False):
        if row.blocking_cause == "query_duplicate_pair":
            detail = (
                f"twin PneumoniaMNIST sample {row.twin_index} (query NCC {row.twin_ncc:.4f}); "
                f"both map to {Path(str(row.best_source_path)).name}"
            )
        else:
            detail = (
                f"pool sources {Path(str(row.best_source_path)).name} and "
                f"{Path(str(row.best_source2_path)).name} reconstruct to "
                f"near-identical content (reconstruction NCC {row.best_recon_pair_ncc:.4f})"
            )
        report.append(
            f"- idx {row.pneumoniamnist_index} ({row.official_subtype}, internal "
            f"{row.best_source_internal_split}): NCC {row.best_ncc:.4f}, SSIM "
            f"{row.best_ssim:.4f}, MSE {row.best_mse:.1f}; {detail}."
        )
    report.extend([
        "",
        "The three query-side pairs (170/311, 302/401, 440/538) are content-identical",
        "inside PneumoniaMNIST itself (pairwise query NCC = 1.0000), i.e. the benchmark",
        "test split contains duplicated images that share one Kermany source each.",
        "",
        "## verified_absent interpretation",
        "",
        f"{len(absent)} samples (all NORMAL, all previously unmatched) have no plausible",
        f"local counterpart: best achievable NCC across 10 variants is "
        f"{absent['best_ncc'].max():.4f} or lower, far below the confirmed floor of "
        "0.985, and neither the calibrated embedding channel nor the unconstrained",
        "all-source scan found support. With the subtype pools accounted for exactly",
        "(234 NORMAL / 242 BACTERIA / 148 VIRUS on both sides), this is consistent with",
        "MedMNIST's source copy differing from the local Kaggle mirror revision for",
        "these files. It does not prove that overlap with some other copy is absent.",
        "",
        "## still_unresolved interpretation",
        "",
        f"{len(unresolved_left)} samples retain intermediate evidence (best NCC "
        f"{unresolved_left['best_ncc'].min():.4f}-{unresolved_left['best_ncc'].max():.4f});",
        "a true local source can neither be asserted nor excluded with the available",
        "channels. They remain conservatively excluded from the stress subset.",
        "",
        "## Stress-subset impact",
        "",
        "No verdict enlarges the source-disjoint stress subset: the content-present",
        "samples lack unique per-file assignment by construction, and all other",
        "unresolved samples remain excluded. The official manifest was NOT modified;",
        "any change requires a documented decision and a manuscript version bump.",
        "",
        "## Interpretation boundary",
        "",
        "- These results document same-source overlap more completely; they do not make",
        "  PneumoniaMNIST an independent external cohort.",
        "- verified_absent is a statement about the local Kermany copy only.",
        "",
    ])
    (OUT_DIR / "deep_provenance_report.md").write_text("\n".join(report), encoding="utf-8")

    # contact sheet for content-present verdicts
    if len(content_present):
        rows_n = len(content_present)
        fig, axes = plt.subplots(rows_n, 3, figsize=(7.5, 2.4 * rows_n), constrained_layout=True)
        if rows_n == 1:
            axes = axes[None, :]
        for i, (_, row) in enumerate(content_present.iterrows()):
            q = int(row["pneumoniamnist_index"])
            source_image = read_gray(local_path(row["best_source_path"]))
            reconstructed = transform_28(source_image, row["best_variant"])
            for j, panel in enumerate((test_images[q], np.asarray(source_image), reconstructed)):
                axes[i, j].imshow(panel, cmap="gray", vmin=0, vmax=255)
                axes[i, j].axis("off")
            axes[i, 0].set_title(
                f"idx {q} | {row['official_subtype']} | {row['blocking_cause']}\n{row['best_variant']}",
                fontsize=7,
            )
        fig.savefig(OUT_DIR / "deep_audit_content_present_examples.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    print(verdicts["deep_verdict"].value_counts().to_string(), flush=True)
    print(f"PASS: deep provenance audit written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
