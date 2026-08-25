"""Summarize full-budget multi-resolution seed replication.

Scans every run directory under the full-budget root (the primary
20260822 runs plus any <arch>_seed<seed> replication runs produced with
script 36), extracts the held-out-source-matched stress-subset row from
each run's transport metrics, and reports per-seed values plus mean and
sample standard deviation per architecture. Only full-budget runs are
aggregated; the three-epoch exploratory branch is out of scope.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "04_reports/mitigation_20260822/multiresolution_training_full_budget"
OUT = ROOT / "04_reports/mitigation_20260822/multiresolution_seed_replication_summary.csv"
ARCHS = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3-Small"}
METRICS = ["balanced_accuracy", "specificity", "sensitivity", "roc_auc", "pr_auc", "hcr_normal"]


def parse_run(name: str) -> tuple[str, int] | None:
    for arch in ARCHS:
        if name == arch:
            return arch, 20260822
        prefix = f"{arch}_seed"
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return arch, int(name[len(prefix):])
    return None


def main() -> None:
    rows = []
    for run_dir in sorted(RUN_ROOT.iterdir()):
        if not run_dir.is_dir():
            continue
        parsed = parse_run(run_dir.name)
        if parsed is None:
            continue
        arch, seed = parsed
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        transport = pd.read_csv(run_dir / "transport_metrics.csv")
        stress = transport[transport.evaluation.eq("same_source_paired_test")].iloc[-1]
        internal28 = transport[(transport.evaluation.eq("internal_test")) & (transport.resolution.eq(28))].iloc[-1]
        row = {"architecture": ARCHS[arch], "run": run_dir.name, "seed": seed, "epochs_trained": metadata["epochs_trained"], "threshold": round(float(metadata["threshold"]), 4), "cache": bool(metadata.get("input_cache", {}).get("enabled", False))}
        row.update({f"stress_{m}": round(float(stress[m]), 6) for m in METRICS})
        row.update({"internal28_balanced_accuracy": round(float(internal28["balanced_accuracy"]), 6), "internal28_specificity": round(float(internal28["specificity"]), 6)})
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["architecture", "seed"]).reset_index(drop=True)
    summary_rows = []
    for arch_label in frame.architecture.unique():
        sub = frame[frame.architecture.eq(arch_label)]
        agg = {"architecture": arch_label, "run": f"mean_sd_over_{len(sub)}_seeds", "seed": "", "epochs_trained": "", "threshold": ""}
        agg.update({m: f"{sub[m].mean():.4f} +/- {sub[m].std(ddof=1):.4f}" if len(sub) > 1 else f"{sub[m].mean():.4f}" for m in [c for c in frame.columns if c.startswith(("stress_", "internal28"))]})
        summary_rows.append(agg)
    full = pd.concat([frame.astype(str), pd.DataFrame(summary_rows)], ignore_index=True)
    full.to_csv(OUT, index=False)
    print(full.to_string(index=False))


if __name__ == "__main__":
    main()
