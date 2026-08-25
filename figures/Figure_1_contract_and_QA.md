# Figure 1 contract and QA record

## Figure contract

- **Core conclusion:** The primary analysis starts from a verified, deduplicated Kermany source inventory and uses leakage-controlled group splits; the PneumoniaMNIST branch is explicitly a same-source preprocessing stress test, not independent clinical validation.
- **Archetype:** Schematic-led two-panel workflow figure.
- **Target and output:** Journal manuscript, double-column width; editable SVG and PDF plus 600-dpi PNG and baseline RGB TIFF.
- **Backend:** R only for all drawing (`grid` and `grDevices`), implemented in `02_scripts/48_rebuild_figure1_workflow_nature.R`; the R script invokes Poppler only for mechanical PDF-to-SVG/PNG/TIFF conversion.
- **Final size:** 183 mm × 114 mm.
- **Panel map:** (a) excluded contaminated working copy, verified source-cleaning chain, and five prespecified evaluation/audit branches; (b) PneumoniaMNIST mapping chain and same-source stress subset.
- **Evidence hierarchy:** Counts and split assignments are bold; audit methods are secondary; the non-generalization warning is a single high-salience footer.
- **Statistics:** No inferential statistics are plotted. All displayed counts are asserted against `source_data/Figure_1_workflow_values.csv`, which records their authoritative project evidence paths.
- **Integrity statement:** The figure is a schematic and contains no radiographs, representative image selection, AI-generated bitmap content or display-only data transformations. Geometry changes do not alter scientific values.
- **Main reviewer risk:** A reader could misread PneumoniaMNIST as an independent external cohort; panel b and its footer explicitly prevent that interpretation.

## Visual QA checklist

- [x] No text clipping or overlap at 183 mm final width.
- [x] All arrows terminate outside box borders and do not cross text.
- [x] Excluded prior-work branch is visually separate from the formal source chain.
- [x] Downstream audit boxes share a common baseline and bus.
- [x] Panel b boxes share a common baseline and consistent padding.
- [x] Smallest text remains at least 6.5 pt at final size.
- [x] Panel labels are lowercase, bold and positioned consistently.
- [x] SVG/PDF remain vector-editable; PNG/TIFF are 600 dpi.
- [x] Numerical counts match the source-data manifest.

Checklist finalized on 2026-08-25 after three R export/inspection iterations and manuscript-level PDF inspection. The final PNG is 4,317 × 2,692 px; the standalone figure is embedded without clipping on page 3 of the 26-page v18 main PDF.
