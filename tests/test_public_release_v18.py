from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE = (
    PROJECT_ROOT
    if (PROJECT_ROOT / "data").is_dir() and (PROJECT_ROOT / "results").is_dir()
    else PROJECT_ROOT / "04_reports/public_release/github_release_20260825_v18"
)
REPOSITORY_URL = "https://github.com/Bizhi-Wei/chest-radiographs"


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(RELEASE / path, encoding="utf-8-sig")


def test_v18_release_identity_and_metadata() -> None:
    readme = (RELEASE / "README.md").read_text(encoding="utf-8")
    citation = (RELEASE / "CITATION.cff").read_text(encoding="utf-8")
    zenodo = json.loads((RELEASE / "zenodo.json").read_text(encoding="utf-8"))
    assert REPOSITORY_URL in readme
    assert f"{REPOSITORY_URL}/releases/tag/v18" in readme
    assert 'version: "v18"' in citation
    assert "date-released: 2026-08-25" in citation
    assert zenodo["version"] == "v18"
    assert zenodo["creators"] == [
        {"name": "Wei, Bizhi", "orcid": "https://orcid.org/0009-0008-9481-3024"}
    ]


def test_release_has_dual_licences_and_bounded_claims() -> None:
    readme = (RELEASE / "README.md").read_text(encoding="utf-8")
    notes = (RELEASE / "RELEASE_NOTES_v18.md").read_text(encoding="utf-8")
    assert "MIT License" in readme
    assert "Creative Commons Attribution 4.0 International" in readme
    assert "PneumoniaMNIST is a same-source preprocessing stress test" in notes
    assert "independent predominantly adult domain-shift demonstration" in notes
    assert "not pediatric clinical validation" in notes
    assert "method-universality" not in notes


def test_release_contains_no_raw_data_weights_source_panels_or_local_paths() -> None:
    prohibited_suffixes = {
        ".jpeg", ".jpg", ".dcm", ".dicom", ".npz", ".npy", ".pt", ".pth", ".ckpt"
    }
    prohibited_names = {
        "deep_audit_content_present_examples.png",
        "Supplementary_Figure_S1_mapping_examples.png",
        "Supplementary_Figure_S1_mapping_examples.pdf",
        "Supplementary_Figure_S1_mapping_examples.svg",
    }
    text_suffixes = {".csv", ".json", ".md", ".py", ".r", ".tex", ".txt", ".cff", ".tsv"}
    local_paths = (
        re.compile(r"/mnt/[a-z]/", re.IGNORECASE),
        re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\"),
    )
    for path in RELEASE.rglob("*"):
        if not path.is_file():
            continue
        assert path.suffix.lower() not in prohibited_suffixes, path
        assert path.name not in prohibited_names, path
        assert path.stat().st_size < 50 * 1024 * 1024, path
        if path.suffix.lower() in text_suffixes:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            for pattern in local_paths:
                assert not pattern.search(text), path


def test_release_manifest_is_complete_and_hashes_match() -> None:
    manifest_path = RELEASE / "release_file_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    listed = {row["relative_path"] for row in rows}
    actual = {
        path.relative_to(RELEASE).as_posix()
        for path in RELEASE.rglob("*")
        if path.is_file()
        and path.name != manifest_path.name
        and ".git" not in path.parts
        and path.suffix != ".pyc"
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
    }
    assert listed == actual
    for row in rows:
        path = RELEASE / row["relative_path"]
        payload = path.read_bytes()
        assert len(payload) == int(row["size_bytes"]), path
        assert hashlib.sha256(payload).hexdigest() == row["sha256"], path


def test_scripts_41_through_51_are_shipped() -> None:
    code = RELEASE / "code"
    for number in range(41, 52):
        matches = list(code.glob(f"{number}_*"))
        assert len(matches) == 1, (number, matches)
    assert (code / "48_rebuild_figure1_workflow_nature.R").is_file()


def test_v18_manuscript_has_all_main_tables_and_bounded_language() -> None:
    manuscript = (
        RELEASE / "manuscript/Leakage_aware_pneumonia_JXST_submission_v18.md"
    ).read_text(encoding="utf-8")
    numbers = [int(value) for value in re.findall(r"^\*\*Table (\d+)\.", manuscript, re.MULTILINE)]
    assert numbers == list(range(1, 14))
    assert "predominantly adult" in manuscript
    assert "no consistent sex-specific concentration" in manuscript
    assert "model- and cohort-agnostic" not in manuscript


def test_rsna_domain_shift_evidence_is_present() -> None:
    metrics = read_csv("results/rsna_domain_shift_metrics.csv")
    assert len(metrics) == 4
    assert set(metrics["n"].astype(int)) == {15232}
    assert metrics["roc_auc"].astype(float).between(0.897, 0.932).all()
    assert metrics["specificity"].astype(float).between(0.36, 0.63).all()
    metadata = json.loads(
        (RELEASE / "results/rsna_domain_shift_metadata.json").read_text(encoding="utf-8")
    )
    assert "predominantly adult" in metadata["interpretation"]
    assert "not pediatric clinical validation" in metadata["interpretation"]


def test_group_separated_recalibration_outputs_match_v18_claims() -> None:
    metrics = read_csv("results/rsna_recalibration_metrics.csv")
    intercept = metrics[
        metrics["variant"].eq("intercept") & metrics["cal_pool_fraction"].eq(1.0)
    ]
    assert len(intercept) == 4
    assert intercept["specificity"].astype(float).between(0.83, 0.90).all()
    assert set(intercept["n"].astype(int)) == {12188}
    split = read_csv("results/rsna_recalibration_split.csv")
    assert split["patient_id"].nunique() > 9000


def test_main_figures_and_editable_tables_are_present() -> None:
    main = RELEASE / "figures/main"
    for number, stem in (
        (1, "workflow"),
        (2, "internal_performance"),
        (3, "paired_probability_shift"),
        (4, "repeated_split_performance"),
    ):
        for suffix in ("pdf", "svg", "png"):
            path = main / f"Figure_{number}_{stem}_v18.{suffix}"
            assert path.is_file() and path.stat().st_size > 1000, path
    individual = sorted((RELEASE / "tables/individual").glob("Table_*_v18.docx"))
    assert len(individual) == 13
    combined = RELEASE / "tables/Tables_01_to_13_JXST_v18.docx"
    with zipfile.ZipFile(combined) as archive:
        document_xml = archive.read("word/document.xml")
    assert document_xml.count(b"<w:tbl>") == 13


def test_deep_audit_release_is_numeric_only() -> None:
    verdicts = read_csv("results/deep_provenance_verdicts.csv")
    evidence = read_csv("results/deep_provenance_candidate_evidence.csv")
    assert len(verdicts) > 0
    assert len(evidence) > 0
    assert not (RELEASE / "figures/deep_audit_content_present_examples.png").exists()
    for frame in (verdicts, evidence):
        for column in frame.select_dtypes(include=["object", "string"]).columns:
            values = frame[column].fillna("").astype(str)
            assert not values.str.contains(r"/mnt/[a-z]/", regex=True, case=False).any()
