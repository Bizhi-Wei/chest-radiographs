#!/usr/bin/env python3
"""Prepare the privacy-audited public release aligned with manuscript v18."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "04_reports/public_release/github_release_20260825_v18"
REPOSITORY_URL = os.environ.get(
    "PUBLIC_REPOSITORY_URL", "https://github.com/Bizhi-Wei/chest-radiographs"
).strip().rstrip("/")
TAG = "v18"


def load_v3_builder():
    path = Path(__file__).with_name("40_prepare_public_release_v3.py")
    spec = importlib.util.spec_from_file_location("public_release_v3_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load release helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v3 = load_v3_builder()


EXTRA_CSV_FILES = {
    "results/grouping_sensitivity_metrics.csv": "04_reports/grouping_sensitivity_20260823/grouping_sensitivity_metrics.csv",
    "results/grouping_sensitivity_overlap.csv": "04_reports/grouping_sensitivity_20260823/grouping_sensitivity_overlap.csv",
    "results/grouping_sensitivity_splits.csv": "04_reports/grouping_sensitivity_20260823/grouping_sensitivity_splits.csv",
    "results/deep_provenance_verdicts.csv": "04_reports/provenance_deep_audit_20260823/deep_audit_verdicts.csv",
    "results/deep_provenance_candidate_evidence.csv": "04_reports/provenance_deep_audit_20260823/deep_audit_candidate_evidence.csv",
    "results/nih_proof_of_concept_cohort_selection.csv": "04_reports/independent_domain_shift_20260823/cohort_selection.csv",
    "results/nih_proof_of_concept_metrics.csv": "04_reports/independent_domain_shift_20260823/domain_shift_metrics.csv",
    "results/rsna_cohort_selection.csv": "04_reports/rsna_independent_domain_shift_20260823/cohort_selection.csv",
    "results/rsna_domain_shift_metrics.csv": "04_reports/rsna_independent_domain_shift_20260823/domain_shift_metrics.csv",
    "results/rsna_predictions.csv": "04_reports/rsna_operating_point_recovery_20260824/predictions.csv",
    "results/rsna_recalibration_split.csv": "04_reports/rsna_operating_point_recovery_20260824/recalibration_split.csv",
    "results/rsna_recalibration_metrics.csv": "04_reports/rsna_operating_point_recovery_20260824/recalibration_metrics.csv",
    "results/rsna_overlap_exclusion_metrics.csv": "04_reports/rsna_operating_point_recovery_20260824/overlap_exclusion_metrics.csv",
    "results/rsna_view_stratified_metrics.csv": "04_reports/rsna_operating_point_recovery_20260824/view_stratified_metrics.csv",
    "results/rsna_oracle_thresholds.csv": "04_reports/rsna_operating_point_recovery_20260824/oracle_thresholds.csv",
    "results/rsna_age_stratified_metrics.csv": "04_reports/rsna_age_oracle_robustness_20260824/age_stratified_metrics.csv",
    "results/rsna_oracle_threshold_bootstrap.csv": "04_reports/rsna_age_oracle_robustness_20260824/oracle_threshold_bootstrap.csv",
    "results/rsna_gender_stratified_metrics.csv": "04_reports/rsna_stratified_recalibration_universality_20260824/gender_stratified_metrics.csv",
    "results/rsna_view_conditional_recalibration.csv": "04_reports/rsna_stratified_recalibration_universality_20260824/view_conditional_recalibration.csv",
    "figures/source_data/Figure_1_workflow_values.csv": "04_reports/figures_submission_v18/source_data/Figure_1_workflow_values.csv",
    "tables/Table_export_manifest_v18.csv": "04_reports/tables_submission_v18/Table_export_manifest_v18.csv",
}

EXTRA_JSON_FILES = {
    "results/grouping_sensitivity_metadata.json": "04_reports/grouping_sensitivity_20260823/metadata.json",
    "results/deep_provenance_embedding_calibration.json": "04_reports/provenance_deep_audit_20260823/embedding_calibration.json",
    "results/nih_proof_of_concept_metadata.json": "04_reports/independent_domain_shift_20260823/metadata.json",
    "results/rsna_domain_shift_metadata.json": "04_reports/rsna_independent_domain_shift_20260823/metadata.json",
    "results/rsna_operating_point_recovery_metadata.json": "04_reports/rsna_operating_point_recovery_20260824/metadata.json",
    "results/rsna_age_oracle_metadata.json": "04_reports/rsna_age_oracle_robustness_20260824/metadata.json",
    "results/rsna_stratified_recalibration_metadata.json": "04_reports/rsna_stratified_recalibration_universality_20260824/metadata.json",
}

EXTRA_TEXT_FILES = {
    "reports/grouping_sensitivity_summary.md": "04_reports/grouping_sensitivity_20260823/summary_report.md",
    "reports/deep_provenance_report.md": "04_reports/provenance_deep_audit_20260823/deep_provenance_report.md",
    "reports/submission_v18_layout_QA.md": "04_reports/submission_v18_layout_QA.md",
    "manuscript/Leakage_aware_pneumonia_JXST_submission_v18.md": "05_manuscript/Leakage_aware_pneumonia_JXST_submission_v18.md",
    "manuscript/figure_legends_JXST_v18.md": "05_manuscript/figure_legends_JXST_v18.md",
    "figures/Figure_1_contract_and_QA.md": "04_reports/figures_submission_v18/Figure_1_contract_and_QA.md",
    "figures/README_figures_v18.md": "04_reports/figures_submission_v18/main/README_figures_v18.md",
    "figures/Figure_export_QA_v18.tsv": "04_reports/figures_submission_v18/main/Figure_export_QA_v18.tsv",
    "figures/Figure_1_export_QA.tsv": "04_reports/figures_submission_v18/qa/Figure_1_export_QA.tsv",
    "tables/README_tables_v18.md": "04_reports/tables_submission_v18/README_tables_v18.md",
}

SCRIPT_FILES = [
    *v3.SCRIPT_FILES,
    "41_grouping_sensitivity_analysis.py",
    "42_independent_domain_shift_evaluation.py",
    "43_deep_provenance_embedding_audit.py",
    "44_rsna_independent_domain_shift_evaluation.py",
    "45_rsna_operating_point_recovery.py",
    "46_rsna_age_oracle_robustness.py",
    "47_rsna_stratified_recalibration_universality.py",
    "48_rebuild_figure1_workflow_nature.R",
    "49_export_submission_figures_v18.R",
    "50_export_submission_tables_v18.py",
    "51_prepare_public_release_v18.py",
]


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def write_release_documents() -> None:
    readme = f"""# Leakage-aware pediatric pneumonia classification: v18 code and derived data

This repository accompanies the manuscript *Leakage-aware evaluation of deep learning for pediatric pneumonia classification on chest radiographs* by Bizhi Wei.

Public repository: {REPOSITORY_URL}

Release/tag: [{TAG}]({REPOSITORY_URL}/releases/tag/{TAG})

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
"""
    release_notes = f"""# v18 public release

Release date: 2026-08-25
Tag: `{TAG}`

## What is included

- Scripts 41--47 and their de-identified derived outputs for grouping sensitivity, provenance auditing, independent RSNA evaluation, operating-point recovery, age/oracle robustness, and stratified recalibration.
- R source for the rebuilt Figure 1 plus the R-controlled main-figure export workflow.
- The v18 manuscript Markdown, figure legends, Figures 1--4, and editable Tables 1--13.
- Script 51 and a SHA-256 manifest for reproducible, privacy-audited release assembly.

## Scientific boundary

The release preserves the manuscript's bounded claims: PneumoniaMNIST is a same-source preprocessing stress test; RSNA is an independent predominantly adult domain-shift demonstration, not pediatric clinical validation; target-domain repair is group-separated and its effects remain checkpoint- and stratum-dependent.

## Excluded material

No original radiographs, DICOM files, dataset arrays, model weights, Grad-CAM source-image panels, mapping contact sheets, or deep-audit image montage are included.
"""
    citation = f"""cff-version: 1.2.0
message: "If you use this code or derived data, please cite the accompanying manuscript."
title: "Leakage-aware evaluation of deep learning for pediatric pneumonia classification on chest radiographs: v18 code and derived data"
type: software
authors:
  - family-names: Wei
    given-names: Bizhi
    orcid: "https://orcid.org/0009-0008-9481-3024"
version: "{TAG}"
date-released: 2026-08-25
repository-code: "{REPOSITORY_URL}"
url: "{REPOSITORY_URL}/releases/tag/{TAG}"
keywords:
  - pediatric pneumonia
  - chest radiograph
  - data leakage
  - provenance audit
  - calibration
  - domain shift
  - preprocessing shift
"""
    zenodo = {
        "title": "Leakage-aware evaluation of deep learning for pediatric pneumonia classification on chest radiographs: v18 code and derived data",
        "version": TAG,
        "publication_date": "2026-08-25",
        "creators": [{"name": "Wei, Bizhi", "orcid": "https://orcid.org/0009-0008-9481-3024"}],
        "description": "Privacy-audited analysis code, de-identified derived manifests, predictions, bootstrap outputs, tables and non-image figures aligned with manuscript v18. Original radiographs, DICOM images, arrays and model weights are not redistributed.",
        "keywords": ["pediatric pneumonia", "chest radiograph", "data leakage", "provenance audit", "calibration", "domain shift"],
        "license": {"id": "MIT"},
        "notes": "Code is MIT licensed; derived non-code materials are CC BY 4.0. A DOI is minted only if the author connects or uploads this GitHub release to Zenodo.",
        "related_identifiers": [
            {"relation": "isSupplementTo", "identifier": REPOSITORY_URL, "resource_type": "software"}
        ],
    }
    (RELEASE / "README.md").write_text(readme, encoding="utf-8")
    (RELEASE / "RELEASE_NOTES_v18.md").write_text(release_notes, encoding="utf-8")
    (RELEASE / "CITATION.cff").write_text(citation, encoding="utf-8")
    (RELEASE / "zenodo.json").write_text(
        json.dumps(zenodo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name in (".gitignore", "LICENSE", "LICENSE-DATA.md"):
        copy_file(ROOT / "04_reports/public_release/github_release_20260823_v3" / name, RELEASE / name)


def write_manifest() -> None:
    rows = []
    for path in sorted(item for item in RELEASE.rglob("*") if item.is_file()):
        if path.name == "release_file_manifest.csv":
            continue
        payload = path.read_bytes()
        rows.append(
            {
                "relative_path": path.relative_to(RELEASE).as_posix(),
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    pd.DataFrame(rows).to_csv(
        RELEASE / "release_file_manifest.csv", index=False, encoding="utf-8-sig"
    )


def normalize_text_newlines() -> None:
    """Make generated text byte-stable across Windows and Unix release hosts."""

    text_suffixes = {".csv", ".json", ".md", ".py", ".r", ".tex", ".txt", ".cff", ".tsv"}
    text_names = {".gitignore", "LICENSE"}
    for path in sorted(item for item in RELEASE.rglob("*") if item.is_file()):
        if path.suffix.lower() not in text_suffixes and path.name not in text_names:
            continue
        payload = path.read_bytes()
        normalized = payload.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if normalized != payload:
            path.write_bytes(normalized)


def validate_release() -> None:
    prohibited_suffixes = {
        ".jpeg", ".jpg", ".dcm", ".dicom", ".npz", ".npy", ".pt", ".pth", ".ckpt"
    }
    text_suffixes = {".csv", ".json", ".md", ".py", ".r", ".tex", ".txt", ".cff", ".tsv"}
    local_paths = (
        re.compile(r"/mnt/[a-z]/", re.IGNORECASE),
        re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\"),
    )
    errors: list[str] = []
    for path in sorted(item for item in RELEASE.rglob("*") if item.is_file()):
        relative = path.relative_to(RELEASE)
        if path.suffix.lower() in prohibited_suffixes:
            errors.append(f"Prohibited raw/model file: {relative}")
        if path.stat().st_size >= 50 * 1024 * 1024:
            errors.append(f"File exceeds 50 MiB GitHub release policy: {relative}")
        if path.suffix.lower() in text_suffixes:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            for pattern in (*v3.PRIVATE_ROOTS, *local_paths):
                if pattern.search(text):
                    errors.append(f"Unsanitized local path in {relative}")
                    break
    prohibited_names = {
        "deep_audit_content_present_examples.png",
        "Supplementary_Figure_S1_mapping_examples.png",
        "Supplementary_Figure_S1_mapping_examples.pdf",
        "Supplementary_Figure_S1_mapping_examples.svg",
    }
    for path in RELEASE.rglob("*"):
        if path.is_file() and path.name in prohibited_names:
            errors.append(f"Source-image panel must not be released: {path.relative_to(RELEASE)}")
    if errors:
        raise RuntimeError("Release validation failed:\n" + "\n".join(errors))


def main() -> None:
    if REPOSITORY_URL != "https://github.com/Bizhi-Wei/chest-radiographs":
        raise ValueError("PUBLIC_REPOSITORY_URL must match the verified public repository.")
    if RELEASE.exists() and any(RELEASE.iterdir()):
        raise FileExistsError(f"Release directory already contains files: {RELEASE}")
    RELEASE.mkdir(parents=True, exist_ok=True)

    csv_files = {**v3.CSV_FILES, **EXTRA_CSV_FILES}
    json_files = {**v3.JSON_FILES, **EXTRA_JSON_FILES}
    text_files = {
        key: value
        for key, value in v3.TEXT_FILES.items()
        if not key.startswith("manuscript/")
    }
    text_files.update(EXTRA_TEXT_FILES)

    for destination, source in csv_files.items():
        v3.sanitize_csv(ROOT / source, RELEASE / destination)
    for destination, source in json_files.items():
        v3.write_json(ROOT / source, RELEASE / destination)
    for destination, source in text_files.items():
        v3.write_text(ROOT / source, RELEASE / destination)
    for filename in SCRIPT_FILES:
        copy_file(ROOT / "02_scripts" / filename, RELEASE / "code" / filename)
    copy_file(
        ROOT / "tests/test_public_release_v18.py",
        RELEASE / "tests/test_public_release_v18.py",
    )

    for stem in (
        "Supplementary_Figure_S2_paired_logit_shift",
        "Supplementary_Figure_S3_threshold_crossing",
        "Supplementary_Figure_S4_probability_ecdf",
    ):
        for suffix in (".png", ".pdf", ".svg"):
            copy_file(
                ROOT / "04_reports/figures_submission_v2/supplementary" / f"{stem}{suffix}",
                RELEASE / "figures/supplementary" / f"{stem}{suffix}",
            )
    for stem in (
        "Figure_1_workflow_v18",
        "Figure_2_internal_performance_v18",
        "Figure_3_paired_probability_shift_v18",
        "Figure_4_repeated_split_performance_v18",
    ):
        for suffix in (".png", ".pdf", ".svg"):
            copy_file(
                ROOT / "04_reports/figures_submission_v18/main" / f"{stem}{suffix}",
                RELEASE / "figures/main" / f"{stem}{suffix}",
            )

    table_dir = ROOT / "04_reports/tables_submission_v18"
    copy_file(
        table_dir / "Tables_01_to_13_JXST_v18.docx",
        RELEASE / "tables/Tables_01_to_13_JXST_v18.docx",
    )
    for source in sorted((table_dir / "individual").glob("Table_*_v18.docx")):
        copy_file(source, RELEASE / "tables/individual" / source.name)

    write_release_documents()
    normalize_text_newlines()
    validate_release()
    write_manifest()
    normalize_text_newlines()
    validate_release()
    files = sum(1 for path in RELEASE.rglob("*") if path.is_file())
    size = sum(path.stat().st_size for path in RELEASE.rglob("*") if path.is_file())
    print(f"PASS: v18 public release prepared at {RELEASE} ({files} files, {size} bytes).")


if __name__ == "__main__":
    main()
