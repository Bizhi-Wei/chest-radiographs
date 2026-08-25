# Grouping-rule sensitivity analysis (2026-08-23)

Script `02_scripts/41_grouping_sensitivity_analysis.py` rebuilds the 70/15/15 stratified split three times with the exact primary subset-sum algorithm (per-class seeds 42 / 100042, mirroring script 12) under three filename-inference rules, and evaluates the frozen primary checkpoints (ResNet18 at 0.450, MobileNetV3-Small at 0.345) on each variant's test set. No retraining and no threshold re-selection.

## Variants

- **A_primary**: the project rule -- PNEUMONIA by `person<N>`, NORMAL by `NORMAL2-IM-<n>`/`IM-<n>`.
- **B_strict**: additionally merges NORMAL families by IM number alone (`IM-<n>` and `NORMAL2-IM-<n>` become one group).
- **C_loose**: every image is its own group (patient-level correlation ignored; image-level split).

## Results (internal test, frozen thresholds)

| Variant | Model | Accuracy (95% CI) | Specificity | ROC AUC | Test groups |
|---|---|---|---|---|---|
| A_primary | ResNet18 | 0.9737 (0.9628-0.9839) | 0.9662 | 0.9968 | 461 |
| A_primary | MobileNetV3-Small | 0.9622 (0.9493-0.9741) | 0.9241 | 0.9932 | 461 |
| B_strict | ResNet18 | 0.9794 (0.9693-0.9880) | 0.9873 | 0.9986 | 413 |
| B_strict | MobileNetV3-Small | 0.9599 (0.9444-0.9736) | 0.9156 | 0.9919 | 413 |
| C_loose | ResNet18 | 0.9920 (0.9851-0.9977) | 0.9916 | 0.9994 | 873 |
| C_loose | MobileNetV3-Small | 0.9714 (0.9599-0.9817) | 0.9367 | 0.9956 | 873 |

Variant A reproduces the primary split and the frozen-model manuscript values exactly (accuracy, specificity, CIs and 461 test groups identical), which independently validates the harness.

Cross-split overlap of primary-rule patient ids under each variant's split: A = 0/3,117; B = 0/3,117; **C = 736/3,117 (23.6%)**.

## Interpretation

1. **Robust to stricter grouping.** Merging NORMAL IM families (B) leaves every conclusion unchanged: differences from A are within bootstrap intervals (ResNet18 slightly higher, MobileNetV3-Small slightly lower). If the filename inference missed same-patient merges of this form, the leakage-controlled conclusions would not be threatened.
2. **Quantified cost of ignoring patient grouping.** The loose image-level split (C) places 23.6% of inferred patients in more than one split and inflates frozen ResNet18 test accuracy by +1.8 points (0.9737 -> 0.9920) and specificity by +2.5 points (0.9662 -> 0.9916); MobileNetV3-Small gains +0.9 points. This is the concrete leakage inflation the patient/group control prevents, measured with the same frozen models and thresholds.
3. **Manuscript use.** The limitation "patient/group identifiers were inferred from filenames" can now be accompanied by a bounded sensitivity statement: conclusions are insensitive to a stricter inference rule, and the loose rule's inflation is +0.9 to +1.8 accuracy points rather than an order-of-magnitude effect, in this cohort.

## Outputs

- `grouping_sensitivity_splits.csv` -- images/groups per variant, class and split.
- `grouping_sensitivity_metrics.csv` -- full metric set with bootstrap intervals.
- `grouping_sensitivity_overlap.csv` -- primary-rule patient overlap per variant.
- `metadata.json` -- seeds, algorithm provenance, frozen thresholds.
