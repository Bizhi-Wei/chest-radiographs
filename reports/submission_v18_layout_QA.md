# JXST submission v18 layout QA

Date: 2026-08-25

## Scope

Presentation-only revision of the scientifically frozen v17 manuscript: R-native Figure 1 replacement plus Nature-leaning typography, paragraph and float-layout refinement. No result, table value, citation or bounded scientific claim changed.

## Figure 1

- R source: `02_scripts/48_rebuild_figure1_workflow_nature.R`
- Final size: 183 × 114 mm.
- Deliverables: editable PDF/SVG and 600-dpi PNG/TIFF.
- Source-value assertions: 19 displayed counts checked against `04_reports/figures_submission_v18/source_data/Figure_1_workflow_values.csv` during every export.
- Visual review: three iterations; no clipping, overlapping text, crossed arrows or disconnected branches in the final export.

## Standalone main-figure assets

- Figures 1--4 are collected under `04_reports/figures_submission_v18/main/` as PDF, SVG, 600-dpi PNG and 600-dpi TIFF files.
- The raster alternatives use a 183-mm final width; heights remain proportional to each frozen vector source.
- Figure 1 remains the R-native rebuild. Figures 2--4 preserve their frozen editable vector content; R controls the versioned export, final-width raster rendering and file-level QA.
- `README_figures_v18.md` records the claim/evidence/archetype contract; `Figure_export_QA_v18.tsv` records dimensions, file sizes, backend provenance and PASS status for all 16 figure files.

## Standalone main-table assets

- Tables 1--13 are exported from the authoritative v18/v17 builder data frames rather than extracted from PDF.
- `04_reports/tables_submission_v18/individual/` contains 13 editable one-table DOCX files.
- `Tables_01_to_13_JXST_v18.docx` contains all 13 tables in numbered order with per-table portrait/landscape sections.
- `Table_export_manifest_v18.csv` records caption, row/column count, orientation, font size, source and PASS status.

## Manuscript typography and layout

- DOCX: Arial 10.5-pt body, 1.15 line spacing, 6-pt paragraph spacing, justified body text, 14/11.5/10.5-pt heading hierarchy, 8.5-pt captions, widow/orphan and keep-with-next controls.
- LaTeX/PDF: Helvetica-compatible sans serif, 1.10 line spacing, restrained blue heading hierarchy, justified captions, widow/orphan penalties and balanced float spacing.
- Figure 2 moved before the wide Table 2 within the same Results subsection to remove a stranded three-line portrait page; content and cross-references are unchanged.
- Landscape tables remain landscape for legibility; short wide tables are vertically balanced where the page transition permits.

## Compile and visual checks

- Main PDF: 26 pages; inspected pages 1, 3–5, 9 and 26 at 150 dpi, plus a page-by-page extracted-text density audit.
- Blinded PDF: 26 pages, built from the same v18 LaTeX source layer.
- Logs: zero `Overfull`, `Underfull`, `LaTeX Error`, undefined control sequence, undefined reference or fatal-error entries.
- No empty page remains. Figure 1 is readable on page 3; Figure 2 fills the former sparse page 4; Table 2 is centered on page 5; all 21 references fit on the final page without clipping.

## Automated validation

- v18-specific consistency suite: 9 passed.
- Full project suite: 125 passed.
- DOCX media hash confirms the embedded Figure 1 is byte-identical to the final 600-dpi PNG.
- Submission-package figure and table files are byte-identical to their project sources.
- The final v18 package contains 44 files, including 16 figure formats, 13 individual table DOCX files, one combined table DOCX and both export manifests.

## Residual author-only checks

- Open all v18 DOCX files in Microsoft Word, update page-number fields and run print preview on the submission workstation.
- Verify live ScholarOne fields and upload roles.
- Upload either the individual table files or the combined table file unless the portal explicitly requests both.
- Publish the prepared v18-aligned public release before or upon article publication.
