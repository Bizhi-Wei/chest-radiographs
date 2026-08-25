# Leakage-aware pediatric pneumonia classification: v18 code and derived data

This repository accompanies the manuscript *Leakage-aware evaluation of deep learning for pediatric pneumonia classification on chest radiographs* by Bizhi Wei.

Public repository: https://github.com/Bizhi-Wei/chest-radiographs

Release/tag: [v18](https://github.com/Bizhi-Wei/chest-radiographs/releases/tag/v18)

## Scope

This v18-aligned release contains analysis and audit code through script 51, de-identified derived manifests, saved predictions, bootstrap outputs, manuscript tables, and non-image statistical figures. It covers leakage-controlled internal evaluation, the same-source PneumoniaMNIST preprocessing stress test, multiresolution transportability and mitigation, grouping-rule sensitivity, deep provenance auditing, the independent predominantly adult RSNA domain-shift evaluation, and the group-separated operating-point recovery analyses.

PneumoniaMNIST is derived from the same Kermany pediatric chest-radiograph source collection and is not an independent external clinical cohort. The RSNA cohort is an independent, predominantly adult domain-shift demonstration and is not pediatric clinical validation.

## Data exclusions

This release does not redistribute original Kermany radiographs, PneumoniaMNIST arrays, RSNA DICOM images, model checkpoints, Grad-CAM radiograph panels, source-mapping contact sheets, or the deep-audit image montage. Those items remain subject to their original licences or contain source-image pixels. Local absolute paths were replaced with repository-relative identifiers.

## Reproduction and verification

Install `code/requirements.txt`, inspect the script headers for inputs, and run `pytest -q`. The public-release tests verify the file manifest, privacy exclusions, v18 manuscript/table identity, external-cohort metrics, operating-point recovery outputs, and figure assets. Frozen thresholds and calibration parameters must not be refitted on evaluation data except in the explicitly group-separated target-domain recalibration experiments.

## Licences

- Source code is licensed under the MIT License; see `LICENSE`.
- Derived non-code materials are licensed under the Creative Commons Attribution 4.0 International License; see `LICENSE-DATA.md`.
- Original radiographs, dataset arrays, annotations and other third-party materials are not redistributed and remain governed by their providers' terms.
