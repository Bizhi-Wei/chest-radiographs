# Primary-model deterministic regeneration report (2026-08-22)

Script `02_scripts/39_deterministic_primary_regeneration.py` retrained both primary internal models with the exact documented recipe under full determinism (fixed Python/NumPy/Torch/CUDA seeds, deterministic cuDNN, benchmark disabled, CUBLAS workspace pinned, deterministic algorithms warn-only, seeded 2-worker loading, lossless RGB input cache). Purpose: close the serialized-reproducibility gap of the original primary runs. The frozen primary checkpoints are untouched and remain the formal record; this is a parallel verification track.

## Side-by-side results (internal test, validation-selected threshold)

| Model / run | Epochs (best/stop) | Threshold | Accuracy | F1 | Sensitivity | Specificity | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|---|---|
| ResNet18 frozen (unseeded original) | unknown / unknown | 0.450 | 0.9737 | 0.9818 | 0.9764 | 0.9662 | 0.9968 | 0.9988 |
| ResNet18 regen (seed 42, deterministic) | 1 / 8 | 0.405 | 0.9599 | 0.9725 | 0.9717 | 0.9283 | 0.9909 | 0.9967 |
| ResNet18 regen 95% group-bootstrap CI | | | 0.9452--0.9720 | 0.9610--0.9808 | 0.9575--0.9832 | 0.8924--0.9575 | 0.9861--0.9945 | 0.9944--0.9981 |
| MobileNetV3-Small frozen (seeded original) | 6 / 11 | 0.345 | 0.9622 | 0.9741 | 0.9764 | 0.9241 | 0.9932 | 0.9976 |
| MobileNetV3-Small regen (seed 42, deterministic) | 6 / 11 | 0.350 | 0.9656 | 0.9764 | 0.9764 | 0.9367 | 0.9933 | 0.9976 |
| MobileNetV3-Small regen 95% CI | | | 0.9533--0.9773 | 0.9668--0.9846 | 0.9634--0.9880 | 0.9073--0.9661 | 0.9897--0.9964 | 0.9961--0.9987 |

## Findings

1. **MobileNetV3-Small reproduces.** Best epoch (6), stop epoch (11), threshold (0.350 vs 0.345) and all test metrics match the frozen record within noise. This verifies that the regenerated recipe implementation is faithful to the original pipeline; the original MobileNet script ran a complete seeding routine, which is why it reproduces.
2. **ResNet18 does not reproduce its frozen value, and the reason is documented.** The original ResNet18 script declared `SEED=42` but never invoked a seeding routine, ran with cuDNN benchmark enabled, and its terminal epoch was never serialized. The deterministic seed-42 draw lands at accuracy 0.9599 (CI 0.9452--0.9720) with specificity 0.9283: the frozen 0.9737 sits at or above the upper confidence bound of the deterministic distribution. In this seeded run validation accuracy peaked at epoch 1 (0.9622) and never improved by the 0.001 minimum, so the epoch-1 checkpoint was selected per the documented best-validation-accuracy rule.
3. **Consistency with the manuscript's seed-sensitivity theme.** The v9 mitigation analyses showed that single-seed conclusions can sit at the optimistic end of a seed distribution. The primary ResNet18 result now has the same character: its frozen value was one draw from an unseeded distribution and cannot be regenerated deterministically. The project record now states this quantitatively instead of as an open caveat.

## What is now serialized that was not before

- Complete hyperparameters, thresholds, epoch histories, per-run environment (Python/PyTorch/torchvision/CUDA versions), determinism flags and cache usage in `metadata.json` per architecture.
- Test predictions with patient/group ids (`test_predictions.csv`) and 1,000-resample group-bootstrap intervals (seed 20260805).
- The training script itself is parameterized, so `PNEUMONIA_PR_SEED` sweeps are one command away.

## Recommended manuscript use

Report the regeneration as a reproducibility verification: MobileNetV3-Small reproduces; ResNet18's frozen value reflects an unseeded, non-serialized run and the deterministic seed-42 replacement is 0.9599 (0.9452--0.9720). This directly upgrades the existing limitation sentence ("exact training-time package versions and the terminal epoch were not serialized") into a quantified, partially remediated statement.
