#!/usr/bin/env Rscript

# Export the four v18 main-manuscript figures into one submission-ready folder.
# Figure 1 is the R-native v18 rebuild. Figures 2--4 retain their frozen vector
# content; R performs the versioned export and creates final-width 600-dpi
# PNG/TIFF files without changing plotted values, labels, colours or geometry.

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
if (length(file_arg) != 1L) stop("Run this script with Rscript or R --file.")
script_path <- normalizePath(sub("^--file=", "", file_arg), mustWork = TRUE)
root <- normalizePath(file.path(dirname(script_path), ".."), mustWork = TRUE)

source_v2 <- file.path(root, "04_reports", "figures_submission_v2", "main")
output_dir <- file.path(root, "04_reports", "figures_submission_v18", "main")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

final_width_mm <- 183
final_dpi <- 600L
target_width_px <- as.integer(round(final_width_mm / 25.4 * final_dpi))

figures <- data.frame(
  number = 1:4,
  stem = c(
    "Figure_1_workflow",
    "Figure_2_internal_performance",
    "Figure_3_paired_probability_shift",
    "Figure_4_repeated_split_performance"
  ),
  core_conclusion = c(
    "A provenance-first workflow removed local contamination and constrained evaluation units before modelling.",
    "Frozen models show high internal ranking performance while reliability changes after validation-fitted temperature scaling.",
    "The 28 x 28 transformation shifts probability scale and causes harmful crossings of frozen thresholds.",
    "Leakage-controlled internal performance is reproducible across five independently trained group splits."
  ),
  evidence_role = c(
    "Study flow and audit denominators",
    "Internal discrimination and calibration",
    "Paired preprocessing-shift evidence",
    "Repeated-split robustness"
  ),
  archetype = c(
    "schematic-led composite",
    "quantitative grid",
    "quantitative comparison",
    "quantitative grid"
  ),
  stringsAsFactors = FALSE
)

png_dimensions <- function(path) {
  con <- file(path, "rb")
  on.exit(close(con), add = TRUE)
  signature <- readBin(con, "raw", n = 24L)
  if (length(signature) != 24L || rawToChar(signature[2:4]) != "PNG") {
    stop("Invalid PNG signature: ", path)
  }
  unsigned <- function(x) ifelse(x < 0, x + 256, x)
  bytes <- unsigned(as.integer(signature))
  c(
    width = sum(bytes[17:20] * 256^(3:0)),
    height = sum(bytes[21:24] * 256^(3:0))
  )
}

read_ppm_rgb <- function(path) {
  payload <- readBin(path, what = "raw", n = file.info(path)$size)
  cursor <- 1L
  whitespace <- as.raw(c(9L, 10L, 13L, 32L))

  next_token <- function() {
    while (cursor <= length(payload) && payload[[cursor]] %in% whitespace) {
      cursor <<- cursor + 1L
    }
    if (cursor > length(payload)) stop("Unexpected end of PPM header: ", path)
    if (payload[[cursor]] == as.raw(35L)) {
      while (cursor <= length(payload) && payload[[cursor]] != as.raw(10L)) {
        cursor <<- cursor + 1L
      }
      return(next_token())
    }
    start <- cursor
    while (cursor <= length(payload) && !(payload[[cursor]] %in% whitespace)) {
      cursor <<- cursor + 1L
    }
    rawToChar(payload[start:(cursor - 1L)])
  }

  magic <- next_token()
  width <- as.integer(next_token())
  height <- as.integer(next_token())
  max_value <- as.integer(next_token())
  if (magic != "P6" || max_value != 255L) stop("Expected an 8-bit binary RGB PPM export.")
  if (payload[[cursor]] == as.raw(13L) && payload[[cursor + 1L]] == as.raw(10L)) {
    cursor <- cursor + 2L
  } else {
    cursor <- cursor + 1L
  }
  pixels <- payload[cursor:length(payload)]
  expected_bytes <- as.double(width) * as.double(height) * 3
  if (length(pixels) != expected_bytes) {
    stop("Unexpected PPM pixel byte count: ", length(pixels), " != ", expected_bytes)
  }
  list(width = width, height = height, pixels = pixels)
}

write_baseline_tiff <- function(path, raster, dpi = 600L) {
  con <- file(path, open = "wb")
  on.exit(close(con), add = TRUE)
  write_u16 <- function(x) writeBin(as.integer(x), con, size = 2L, endian = "little")
  write_u32 <- function(x) writeBin(as.integer(x), con, size = 4L, endian = "little")
  entry <- function(tag, type, count, value, short_inline = FALSE) {
    write_u16(tag)
    write_u16(type)
    write_u32(count)
    if (short_inline) {
      write_u16(value)
      write_u16(0L)
    } else {
      write_u32(value)
    }
  }

  n_entries <- 13L
  ifd_offset <- 8L
  ifd_bytes <- 2L + n_entries * 12L + 4L
  bits_offset <- ifd_offset + ifd_bytes
  xres_offset <- bits_offset + 6L
  yres_offset <- xres_offset + 8L
  pixel_offset <- yres_offset + 8L
  byte_count <- length(raster$pixels)

  writeBin(charToRaw("II"), con)
  write_u16(42L)
  write_u32(ifd_offset)
  write_u16(n_entries)
  entry(256L, 4L, 1L, raster$width)
  entry(257L, 4L, 1L, raster$height)
  entry(258L, 3L, 3L, bits_offset)
  entry(259L, 3L, 1L, 1L, short_inline = TRUE)
  entry(262L, 3L, 1L, 2L, short_inline = TRUE)
  entry(273L, 4L, 1L, pixel_offset)
  entry(277L, 3L, 1L, 3L, short_inline = TRUE)
  entry(278L, 4L, 1L, raster$height)
  entry(279L, 4L, 1L, byte_count)
  entry(282L, 5L, 1L, xres_offset)
  entry(283L, 5L, 1L, yres_offset)
  entry(284L, 3L, 1L, 1L, short_inline = TRUE)
  entry(296L, 3L, 1L, 2L, short_inline = TRUE)
  write_u32(0L)
  write_u16(8L); write_u16(8L); write_u16(8L)
  write_u32(dpi); write_u32(1L)
  write_u32(dpi); write_u32(1L)
  writeBin(raster$pixels, con)
}

ppm_converter <- Sys.getenv("PDFTOPPM", unset = "")
if (!nzchar(ppm_converter)) {
  candidates <- Sys.which(c("pdftoppm", "pdftoppm.exe"))
  ppm_converter <- unname(candidates[nzchar(candidates)][1])
}
if (!nzchar(ppm_converter) || !file.exists(ppm_converter)) {
  stop("pdftoppm is required for R-controlled PNG/TIFF export; set PDFTOPPM to its executable path.")
}

is_windows_binary <- grepl("\\.exe$", ppm_converter, ignore.case = TRUE)
as_tool_path <- function(path, must_work = TRUE) {
  absolute <- normalizePath(path, mustWork = must_work)
  if (!is_windows_binary) return(absolute)
  converted <- system2("wslpath", c("-w", shQuote(absolute)), stdout = TRUE, stderr = TRUE)
  status <- attr(converted, "status")
  if (!is.null(status) && status != 0L) stop("wslpath failed for: ", absolute)
  converted[[1]]
}

run_ppm_converter <- function(args) {
  output <- system2(ppm_converter, vapply(args, shQuote, character(1)), stdout = TRUE, stderr = TRUE)
  status <- attr(output, "status")
  if (!is.null(status) && status != 0L) {
    stop("pdftoppm failed: ", paste(output, collapse = "\n"))
  }
  invisible(output)
}

qa_rows <- list()
for (row_index in seq_len(nrow(figures))) {
  figure <- figures[row_index, ]
  output_stem <- paste0(figure$stem, "_v18")

  if (figure$number == 1L) {
    source_stem <- file.path(output_dir, output_stem)
  } else {
    source_stem <- file.path(source_v2, figure$stem)
    for (extension in c("pdf", "svg")) {
      source_path <- paste0(source_stem, ".", extension)
      output_path <- file.path(output_dir, paste0(output_stem, ".", extension))
      if (!file.copy(source_path, output_path, overwrite = TRUE, copy.date = TRUE)) {
        stop("Could not export vector figure: ", source_path)
      }
    }

    pdf_path <- file.path(output_dir, paste0(output_stem, ".pdf"))
    output_prefix <- file.path(output_dir, output_stem)
    pdf_for_tool <- as_tool_path(pdf_path)
    prefix_for_tool <- as_tool_path(output_prefix, must_work = FALSE)
    run_ppm_converter(c(
      "-png", "-singlefile", "-scale-to-x", as.character(target_width_px),
      "-scale-to-y", "-1", pdf_for_tool, prefix_for_tool
    ))

    tiff_prefix <- paste0(output_prefix, "_tiff_raster")
    tiff_prefix_for_tool <- as_tool_path(tiff_prefix, must_work = FALSE)
    run_ppm_converter(c(
      "-singlefile", "-scale-to-x", as.character(target_width_px),
      "-scale-to-y", "-1", pdf_for_tool, tiff_prefix_for_tool
    ))
    ppm_path <- paste0(tiff_prefix, ".ppm")
    ppm_raster <- read_ppm_rgb(ppm_path)
    write_baseline_tiff(paste0(output_prefix, ".tiff"), ppm_raster, dpi = final_dpi)
    unlink(ppm_path)
  }

  output_paths <- setNames(
    file.path(output_dir, paste0(output_stem, ".", c("pdf", "svg", "png", "tiff"))),
    c("pdf", "svg", "png", "tiff")
  )
  if (any(!file.exists(output_paths))) stop("Missing export for ", output_stem)
  if (any(file.info(output_paths)$size <= 1000)) stop("Unexpectedly small export for ", output_stem)
  dims <- png_dimensions(output_paths[["png"]])
  final_height_mm <- round(dims[["height"]] / final_dpi * 25.4, 2)

  for (extension in names(output_paths)) {
    is_raster <- extension %in% c("png", "tiff")
    qa_rows[[length(qa_rows) + 1L]] <- data.frame(
      figure = paste("Figure", figure$number),
      format = extension,
      file = basename(output_paths[[extension]]),
      final_width_mm = final_width_mm,
      final_height_mm = final_height_mm,
      resolution_dpi = if (is_raster) final_dpi else NA_integer_,
      pixel_width = if (is_raster) dims[["width"]] else NA_integer_,
      pixel_height = if (is_raster) dims[["height"]] else NA_integer_,
      file_size_bytes = file.info(output_paths[[extension]])$size,
      backend = if (figure$number == 1L) {
        "R grid/grDevices (script 48); R file-level QA (script 49)"
      } else if (is_raster) {
        "R-controlled Poppler render; R-native baseline TIFF writer"
      } else {
        "R versioned export of frozen editable vector source"
      },
      qa_status = "PASS",
      stringsAsFactors = FALSE
    )
  }
}

qa <- do.call(rbind, qa_rows)
qa_path <- file.path(output_dir, "Figure_export_QA_v18.tsv")
write.table(qa, qa_path, sep = "\t", row.names = FALSE, quote = FALSE, na = "vector")

contract_lines <- c(
  "# Main-figure submission assets (v18)",
  "",
  "All four main-manuscript figures are collected here as standalone assets. Scientific content and plotted values are unchanged from the v18 manuscript.",
  "",
  "| Figure | Core conclusion | Evidence role | Archetype |",
  "|---|---|---|---|",
  vapply(seq_len(nrow(figures)), function(i) {
    paste0(
      "| Figure ", figures$number[[i]], " | ", figures$core_conclusion[[i]], " | ",
      figures$evidence_role[[i]], " | ", figures$archetype[[i]], " |"
    )
  }, character(1)),
  "",
  "## Export contract",
  "",
  "- PDF and SVG are the preferred editable vector uploads for line art.",
  "- PNG and TIFF are final-width (183 mm), 600-dpi raster alternatives.",
  "- Figure 1 was drawn natively in R; Figures 2-4 preserve their frozen vector content and were exported/QA-checked under the R-only v18 asset workflow.",
  "- Quantitative source files remain in the formal project reports; no values were recomputed during this packaging step.",
  "- Upload one format per figure unless the journal portal explicitly requests alternatives.",
  "",
  "Detailed dimensions, file sizes and backend provenance are recorded in `Figure_export_QA_v18.tsv`."
)
writeLines(contract_lines, file.path(output_dir, "README_figures_v18.md"), useBytes = TRUE)

cat("PASS: exported Figures 1-4 to PDF, SVG, 600-dpi PNG and 600-dpi TIFF.\n")
cat("PASS: wrote figure contract and file-level QA manifest.\n")
