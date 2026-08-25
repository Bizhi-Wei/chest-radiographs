#!/usr/bin/env python3
"""Export v18 Tables 1--13 as standalone editable Word files.

The data frames and captions are imported from the authoritative v18/v17
manuscript builders. This script changes presentation only: it does not parse
tables from PDF or recompute any scientific value.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "05_manuscript"
sys.path.insert(0, str(MANUSCRIPT))

import build_submission_v18 as v18  # noqa: E402


OUTPUT_DIR = ROOT / "04_reports" / "tables_submission_v18"
INDIVIDUAL_DIR = OUTPUT_DIR / "individual"
COMBINED_DOCX = OUTPUT_DIR / "Tables_01_to_13_JXST_v18.docx"
MANIFEST = OUTPUT_DIR / "Table_export_manifest_v18.csv"
README = OUTPUT_DIR / "README_tables_v18.md"


@dataclass(frozen=True)
class TableSpec:
    number: int
    caption: str
    filename_stem: str
    frame_builder: Callable[[], pd.DataFrame]
    landscape: bool


def configure_sources() -> None:
    v18.configure_v17_module_paths()
    v18.configure_legacy_v18()


def table_specs() -> list[TableSpec]:
    legacy = v18.legacy
    captions = {
        item[0]: item[1]
        for item in v18.v17.TABLES.values()
    }
    wide = {
        item[0]: item[3]
        for item in v18.v17.TABLES.values()
    }
    for number, caption, _, is_wide in v18.v17.MITIGATION_TABLES:
        captions[number] = caption
        wide[number] = is_wide
    captions[3] = "Internal calibration before and after validation-fitted temperature scaling."
    wide[3] = False

    return [
        TableSpec(1, captions[1], "clean_data_audit", legacy.dataset_table, wide[1]),
        TableSpec(2, captions[2], "internal_held_out_performance", legacy.internal_table, wide[2]),
        TableSpec(3, captions[3], "internal_calibration", legacy.calibration_table, wide[3]),
        TableSpec(4, captions[4], "resolution_operating_point_transport", legacy.sweep_table, wide[4]),
        TableSpec(5, captions[5], "repeated_group_splits", legacy.repeated_table, wide[5]),
        TableSpec(6, captions[6], "same_source_stress_subset", legacy.stress_table, wide[6]),
        TableSpec(7, captions[7], "exploratory_multiresolution_mitigation", legacy.mitigation_3ep_table, wide[7]),
        TableSpec(
            8,
            captions[8],
            "full_budget_multiresolution_mitigation",
            lambda: legacy.pd.concat(
                [
                    legacy.full_budget_table("resnet18", "ResNet18-full"),
                    legacy.full_budget_table("mobilenet_v3_small", "MobileNetV3-Small-full"),
                ],
                ignore_index=True,
            ),
            wide[8],
        ),
        TableSpec(9, captions[9], "multiseed_multiresolution_results", legacy.seed_table, wide[9]),
        TableSpec(10, captions[10], "target_domain_recalibration", legacy.frozen_calibration_table, wide[10]),
        TableSpec(11, captions[11], "stacked_mitigation", legacy.stacked_table, wide[11]),
        TableSpec(12, captions[12], "grouping_rule_sensitivity", legacy.grouping_sensitivity_table, wide[12]),
        TableSpec(13, captions[13], "rsna_domain_shift", legacy.rsna_table, wide[13]),
    ]


def set_section_layout(section, landscape: bool) -> None:
    if landscape:
        section.orientation = WD_ORIENT.LANDSCAPE
        if section.page_width < section.page_height:
            section.page_width, section.page_height = section.page_height, section.page_width
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.45)
        section.right_margin = Inches(0.45)
    else:
        section.orientation = WD_ORIENT.PORTRAIT
        if section.page_width > section.page_height:
            section.page_width, section.page_height = section.page_height, section.page_width
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)


def table_font_size(frame: pd.DataFrame, landscape: bool) -> float:
    columns = len(frame.columns)
    if columns >= 11:
        return 5.8
    if columns >= 9:
        return 6.2
    if columns >= 8:
        return 6.6
    if landscape:
        return 7.0
    if columns <= 3:
        return 8.0
    return 7.4


def add_caption(doc: Document, number: int, caption: str) -> None:
    paragraph = doc.add_paragraph(style="Caption")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(6)
    label = paragraph.add_run(f"Table {number}. ")
    label.bold = True
    paragraph.add_run(caption)


def add_table(doc: Document, spec: TableSpec, frame: pd.DataFrame) -> float:
    add_caption(doc, spec.number, spec.caption)
    font_size = table_font_size(frame, spec.landscape)
    v18.legacy.add_dataframe_table(doc, frame, font_size)
    return font_size


def configure_properties(doc: Document, title: str) -> None:
    # OOXML core-property text is limited to 255 characters. The full caption
    # remains visible above the table; only the metadata title is shortened.
    doc.core_properties.title = title if len(title) <= 255 else f"{title[:252]}..."
    doc.core_properties.subject = "Standalone main-manuscript tables for JXST submission v18"
    doc.core_properties.author = "Bizhi Wei"
    doc.core_properties.keywords = "JXST; manuscript; tables; v18"


def write_individual(spec: TableSpec, frame: pd.DataFrame) -> tuple[Path, float]:
    path = INDIVIDUAL_DIR / f"Table_{spec.number:02d}_{spec.filename_stem}_v18.docx"
    doc = Document()
    v18.configure_document_v18(doc)
    set_section_layout(doc.sections[0], spec.landscape)
    configure_properties(doc, f"Table {spec.number}. {spec.caption}")
    font_size = add_table(doc, spec, frame)
    doc.save(path)
    v18.polish_docx(path)
    reopened = Document(path)
    if len(reopened.tables) != 1:
        raise RuntimeError(f"Expected one table in {path}, found {len(reopened.tables)}")
    return path, font_size


def write_combined(specs_and_frames: list[tuple[TableSpec, pd.DataFrame]]) -> None:
    doc = Document()
    v18.configure_document_v18(doc)
    configure_properties(doc, "Main manuscript Tables 1-13 (JXST submission v18)")
    for index, (spec, frame) in enumerate(specs_and_frames):
        if index == 0:
            section = doc.sections[0]
        else:
            section = doc.add_section(WD_SECTION.NEW_PAGE)
        set_section_layout(section, spec.landscape)
        add_table(doc, spec, frame)
    doc.save(COMBINED_DOCX)
    v18.polish_docx(COMBINED_DOCX)
    reopened = Document(COMBINED_DOCX)
    if len(reopened.tables) != 13:
        raise RuntimeError(f"Expected 13 tables in {COMBINED_DOCX}, found {len(reopened.tables)}")


def write_manifest(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "table_number",
        "caption",
        "rows",
        "columns",
        "orientation",
        "table_font_pt",
        "individual_file",
        "source",
        "qa_status",
    ]
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_readme() -> None:
    README.write_text(
        """# Main-table submission assets (v18)

This folder contains the 13 main-manuscript tables as editable standalone Word files. Captions and cell values are imported directly from the authoritative v18/v17 manuscript builders; no table was reconstructed from PDF and no scientific value was recomputed.

## Files

- `individual/`: one DOCX file for each Table 1-13.
- `Tables_01_to_13_JXST_v18.docx`: all 13 tables in one editable Word file, with portrait/landscape sections selected per table.
- `Table_export_manifest_v18.csv`: captions, dimensions, orientation, font size, source and QA status.

## Upload guidance

Use the 13 individual DOCX files when the submission portal requests one file per table. Use the combined DOCX only when the journal asks for a single tables file. Do not upload both sets unless the portal explicitly requests duplicate formats.
""",
        encoding="utf-8",
    )


def main() -> None:
    configure_sources()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INDIVIDUAL_DIR.mkdir(parents=True, exist_ok=True)
    specs = table_specs()
    if [spec.number for spec in specs] != list(range(1, 14)):
        raise RuntimeError("Table specifications must cover Tables 1-13 exactly once and in order.")

    specs_and_frames = [(spec, spec.frame_builder()) for spec in specs]
    manifest_rows: list[dict[str, object]] = []
    for spec, frame in specs_and_frames:
        path, font_size = write_individual(spec, frame)
        manifest_rows.append(
            {
                "table_number": spec.number,
                "caption": spec.caption,
                "rows": len(frame),
                "columns": len(frame.columns),
                "orientation": "landscape" if spec.landscape else "portrait",
                "table_font_pt": font_size,
                "individual_file": str(path.relative_to(OUTPUT_DIR)).replace("\\", "/"),
                "source": "authoritative v18/v17 manuscript builder data frame",
                "qa_status": "PASS",
            }
        )

    write_combined(specs_and_frames)
    write_manifest(manifest_rows)
    write_readme()
    print("PASS: exported 13 individual editable DOCX tables.")
    print("PASS: exported one combined Tables 1-13 DOCX and a QA manifest.")


if __name__ == "__main__":
    main()
