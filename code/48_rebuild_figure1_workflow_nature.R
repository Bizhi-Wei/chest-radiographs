#!/usr/bin/env Rscript

# Rebuild Figure 1 as a submission-grade, R-native workflow schematic.
#
# Backend policy: this script uses only R's grid and grDevices packages for
# drawing and file-level QA. A Poppler pdftocairo binary may be called by R for
# mechanical PDF-to-SVG/PNG/TIFF conversion. No Python plotting or manual SVG
# rewrite step is involved.

suppressPackageStartupMessages(library(grid))

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
if (length(script_arg) != 1L) {
  stop("Run this file with Rscript so the project root can be resolved.")
}

script_path <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
root <- normalizePath(file.path(dirname(script_path), ".."), mustWork = TRUE)
output_dir <- file.path(root, "04_reports", "figures_submission_v18", "main")
source_file <- file.path(
  root,
  "04_reports",
  "figures_submission_v18",
  "source_data",
  "Figure_1_workflow_values.csv"
)
qa_file <- file.path(
  root,
  "04_reports",
  "figures_submission_v18",
  "qa",
  "Figure_1_export_QA.tsv"
)

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(qa_file), recursive = TRUE, showWarnings = FALSE)

values <- read.csv(source_file, stringsAsFactors = FALSE, check.names = FALSE)
lookup <- setNames(as.character(values$value), values$key)

expected <- c(
  prior_placeholders = "746",
  source_images = "5856",
  exact_duplicates_removed = "32",
  retained_images = "5824",
  train_images = "4077",
  validation_images = "874",
  test_images = "873",
  mnist_test_images = "624",
  mapping_confirmed = "549",
  mapping_probable = "1",
  mapping_ambiguous = "48",
  mapping_unmatched = "26",
  mapping_train = "366",
  mapping_validation = "75",
  mapping_test = "109",
  stress_images = "108",
  stress_groups = "68",
  stress_normal = "32",
  stress_pneumonia = "76"
)

missing_keys <- setdiff(names(expected), names(lookup))
if (length(missing_keys)) {
  stop("Missing Figure 1 source-data keys: ", paste(missing_keys, collapse = ", "))
}
if (!all(lookup[names(expected)] == expected)) {
  bad <- names(expected)[lookup[names(expected)] != expected]
  stop("Unexpected Figure 1 source-data values for: ", paste(bad, collapse = ", "))
}

fmt_int <- function(key) format(as.integer(lookup[[key]]), big.mark = ",", scientific = FALSE)

palette <- list(
  ink = "#25313B",
  muted = "#667085",
  divider = "#D9DEE5",
  red_fill = "#FDECE9",
  red_edge = "#C64B45",
  blue_fill = "#EAF3F8",
  blue_edge = "#2F6F91",
  green_fill = "#EEF6E8",
  green_edge = "#668B4A",
  teal_fill = "#E8F5F1",
  teal_edge = "#238678",
  amber_fill = "#FFF4DD",
  amber_edge = "#B96B18",
  purple_fill = "#F4ECF7",
  purple_edge = "#79558C",
  gray_fill = "#F4F5F7",
  gray_edge = "#6B7280"
)

font_family <- "sans"
figure_width_mm <- 183
figure_height_mm <- 114
figure_width_in <- figure_width_mm / 25.4
figure_height_in <- figure_height_mm / 25.4

line_spec <- function(text, bold = FALSE, color = palette$ink, size = 6.9) {
  list(text = text, bold = bold, color = color, size = size)
}

draw_box <- function(x, y, width, height, lines, fill, edge, radius_mm = 1.6) {
  grid.roundrect(
    x = unit(x, "npc"), y = unit(y, "npc"),
    width = unit(width, "npc"), height = unit(height, "npc"),
    r = unit(radius_mm, "mm"),
    gp = gpar(fill = fill, col = edge, lwd = 1.15)
  )
  n <- length(lines)
  gap <- min(0.0245, height / (n + 1.15))
  positions <- y + ((n:1) - (n + 1) / 2) * gap
  for (i in seq_along(lines)) {
    item <- lines[[i]]
    grid.text(
      item$text,
      x = unit(x, "npc"), y = unit(positions[[i]], "npc"),
      gp = gpar(
        fontfamily = font_family,
        fontsize = item$size,
        fontface = if (isTRUE(item$bold)) "bold" else "plain",
        col = item$color,
        lineheight = 1
      )
    )
  }
}

arrow_head <- arrow(type = "closed", angle = 23, length = unit(1.55, "mm"))

draw_arrow <- function(x0, y0, x1, y1, color = palette$muted, lwd = 0.95) {
  grid.lines(
    x = unit(c(x0, x1), "npc"), y = unit(c(y0, y1), "npc"),
    arrow = arrow_head,
    gp = gpar(col = color, fill = color, lwd = lwd, lineend = "round")
  )
}

draw_polyline <- function(xs, ys, color = palette$muted, lwd = 0.95, with_arrow = TRUE) {
  grid.lines(
    x = unit(xs, "npc"), y = unit(ys, "npc"),
    arrow = if (with_arrow) arrow_head else NULL,
    gp = gpar(col = color, fill = color, lwd = lwd, lineend = "round")
  )
}

draw_panel_title <- function(letter, title, y) {
  grid.text(
    letter,
    x = unit(0.018, "npc"), y = unit(y, "npc"), just = c("left", "centre"),
    gp = gpar(fontfamily = font_family, fontsize = 10.5, fontface = "bold", col = palette$ink)
  )
  grid.text(
    title,
    x = unit(0.048, "npc"), y = unit(y, "npc"), just = c("left", "centre"),
    gp = gpar(fontfamily = font_family, fontsize = 9.2, fontface = "bold", col = palette$ink)
  )
}

draw_figure <- function() {
  grid.newpage()
  grid.rect(gp = gpar(fill = "white", col = NA))

  draw_panel_title("a", "Data provenance and leakage-controlled evaluation", 0.965)

  draw_box(
    0.105, 0.815, 0.17, 0.14,
    list(
      line_spec("Excluded prior", bold = TRUE, size = 6.7),
      line_spec("local working copy", bold = TRUE, size = 6.7),
      line_spec(paste0("+", fmt_int("prior_placeholders"), " placeholders"), bold = TRUE, color = palette$red_edge, size = 7.2),
      line_spec("not in source collection", size = 6.5)
    ),
    palette$red_fill, palette$red_edge
  )
  draw_box(
    0.105, 0.635, 0.18, 0.125,
    list(
      line_spec("Prior checkpoints", size = 6.5),
      line_spec("thresholds and calibration", size = 6.5),
      line_spec("discarded", size = 6.5),
      line_spec("manuscript results", bold = TRUE, size = 6.5),
      line_spec("discarded", bold = TRUE, size = 6.5)
    ),
    palette$gray_fill, palette$gray_edge
  )
  draw_arrow(0.105, 0.745, 0.105, 0.7025, palette$red_edge)

  draw_box(
    0.315, 0.815, 0.17, 0.13,
    list(
      line_spec("Verified Kermany", bold = TRUE),
      line_spec("source inventory", bold = TRUE),
      line_spec(paste0(fmt_int("source_images"), " real images"), bold = TRUE, size = 7.4)
    ),
    palette$blue_fill, palette$blue_edge
  )
  draw_box(
    0.505, 0.815, 0.17, 0.13,
    list(
      line_spec("SHA-256 inventory audit", bold = TRUE),
      line_spec(paste0(fmt_int("exact_duplicates_removed"), " exact duplicates"), size = 6.7),
      line_spec("removed", size = 6.7)
    ),
    palette$green_fill, palette$green_edge
  )
  draw_box(
    0.680, 0.815, 0.14, 0.13,
    list(
      line_spec("Retained clean", bold = TRUE, size = 6.7),
      line_spec("cohort", bold = TRUE, size = 6.7),
      line_spec(paste0(fmt_int("retained_images"), " real images"), bold = TRUE, size = 7.2)
    ),
    palette$blue_fill, palette$blue_edge
  )
  draw_box(
    0.865, 0.815, 0.20, 0.13,
    list(
      line_spec("Patient/group split", bold = TRUE),
      line_spec(paste0("Train ", fmt_int("train_images"), " | Val ", fmt_int("validation_images")), bold = TRUE, size = 6.8),
      line_spec(paste0("Test ", fmt_int("test_images")), bold = TRUE, size = 6.8)
    ),
    palette$amber_fill, palette$amber_edge
  )

  draw_arrow(0.400, 0.815, 0.420, 0.815)
  draw_arrow(0.590, 0.815, 0.610, 0.815)
  draw_arrow(0.750, 0.815, 0.765, 0.815)

  bus_y <- 0.590
  draw_polyline(c(0.865, 0.865), c(0.750, bus_y), with_arrow = FALSE)
  draw_polyline(c(0.245, 0.915), c(bus_y, bus_y), with_arrow = FALSE)

  branch_boxes <- list(
    list(
      x = 0.245, w = 0.145, fill = palette$blue_fill, edge = palette$blue_edge,
      lines = list(line_spec("Frozen-model test", bold = TRUE), line_spec("2 architectures"), line_spec("validation thresholds"))
    ),
    list(
      x = 0.415, w = 0.145, fill = palette$purple_fill, edge = palette$purple_edge,
      lines = list(line_spec("Repeated group splits", bold = TRUE, size = 6.5), line_spec("5 independent repeats"), line_spec("reinitialized models"))
    ),
    list(
      x = 0.585, w = 0.145, fill = palette$teal_fill, edge = palette$teal_edge,
      lines = list(line_spec("Calibration", bold = TRUE), line_spec("validation-fitted T"), line_spec("group bootstrap"))
    ),
    list(
      x = 0.760, w = 0.155, fill = palette$amber_fill, edge = palette$amber_edge,
      lines = list(line_spec("Near-duplicate audit", bold = TRUE, size = 6.5), line_spec("hashes and SSIM"), line_spec("ImageNet embeddings"))
    ),
    list(
      x = 0.915, w = 0.115, fill = palette$gray_fill, edge = palette$gray_edge,
      lines = list(line_spec("Grad-CAM", bold = TRUE), line_spec("error audit"))
    )
  )
  for (branch in branch_boxes) {
    draw_box(branch$x, 0.465, branch$w, 0.145, branch$lines, branch$fill, branch$edge)
    draw_arrow(branch$x, bus_y, branch$x, 0.5375)
  }

  grid.lines(
    x = unit(c(0.018, 0.982), "npc"), y = unit(c(0.355, 0.355), "npc"),
    gp = gpar(col = palette$divider, lwd = 0.8)
  )
  draw_panel_title("b", "Post hoc PneumoniaMNIST provenance and preprocessing-shift analysis", 0.315)

  draw_box(
    0.135, 0.185, 0.205, 0.155,
    list(
      line_spec("PneumoniaMNIST test", bold = TRUE),
      line_spec(paste0(fmt_int("mnist_test_images"), " transformed images"), bold = TRUE, size = 7.2),
      line_spec("28 x 28; same source collection", size = 6.5)
    ),
    palette$red_fill, palette$red_edge
  )
  draw_box(
    0.390, 0.185, 0.215, 0.155,
    list(
      line_spec("Source-overlap audit", bold = TRUE),
      line_spec(paste0(fmt_int("mapping_confirmed"), " confirmed | ", fmt_int("mapping_probable"), " probable"), bold = TRUE, size = 6.7),
      line_spec(paste0(fmt_int("mapping_ambiguous"), " ambiguous | ", fmt_int("mapping_unmatched"), " unmatched"), size = 6.6)
    ),
    palette$amber_fill, palette$amber_edge
  )
  draw_box(
    0.635, 0.185, 0.195, 0.155,
    list(
      line_spec("Accepted mappings", bold = TRUE),
      line_spec(paste0("Train ", fmt_int("mapping_train"), " | Val ", fmt_int("mapping_validation")), bold = TRUE, size = 6.8),
      line_spec(paste0("Test ", fmt_int("mapping_test")), bold = TRUE, size = 6.8)
    ),
    palette$purple_fill, palette$purple_edge
  )
  draw_box(
    0.870, 0.185, 0.215, 0.155,
    list(
      line_spec("Held-out-source-matched", bold = TRUE, size = 6.6),
      line_spec("same-source stress subset", bold = TRUE, size = 6.6),
      line_spec(paste0(fmt_int("stress_images"), " images | ", fmt_int("stress_groups"), " groups"), bold = TRUE, size = 7.0),
      line_spec(paste0(fmt_int("stress_normal"), " NORMAL | ", fmt_int("stress_pneumonia"), " PNEUMONIA"), size = 6.5),
      line_spec("no tuning or recalibration", size = 6.5)
    ),
    palette$teal_fill, palette$teal_edge
  )

  draw_arrow(0.2375, 0.185, 0.2825, 0.185)
  draw_arrow(0.4975, 0.185, 0.5375, 0.185)
  draw_arrow(0.7325, 0.185, 0.7625, 0.185)

  grid.text(
    "Same-source stress test of preprocessing and threshold stability - not independent clinical generalization.",
    x = unit(0.5, "npc"), y = unit(0.052, "npc"),
    gp = gpar(fontfamily = font_family, fontsize = 7.0, fontface = "bold", col = palette$red_edge)
  )
}

exports <- list(
  svg = file.path(output_dir, "Figure_1_workflow_v18.svg"),
  pdf = file.path(output_dir, "Figure_1_workflow_v18.pdf"),
  png = file.path(output_dir, "Figure_1_workflow_v18.png"),
  tiff = file.path(output_dir, "Figure_1_workflow_v18.tiff")
)

pdf(
  exports$pdf,
  width = figure_width_in,
  height = figure_height_in,
  pointsize = 8,
  family = "Helvetica",
  bg = "white",
  useDingbats = FALSE,
  compress = TRUE
)
draw_figure()
dev.off()

converter <- Sys.getenv("PDFTOCAIRO", unset = "")
if (!nzchar(converter)) {
  candidates <- Sys.which(c("pdftocairo", "pdftocairo.exe"))
  converter <- unname(candidates[nzchar(candidates)][1])
}
if (!nzchar(converter) || !file.exists(converter)) {
  stop("pdftocairo is required for SVG/PNG/TIFF format conversion; set PDFTOCAIRO to its executable path.")
}

is_windows_binary <- grepl("\\.exe$", converter, ignore.case = TRUE)
as_tool_path <- function(path) {
  absolute <- normalizePath(path, mustWork = file.exists(path))
  if (!is_windows_binary) return(absolute)
  converted <- system2("wslpath", c("-w", shQuote(absolute)), stdout = TRUE, stderr = TRUE)
  status <- attr(converted, "status")
  if (!is.null(status) && status != 0L) {
    stop("wslpath failed for: ", absolute)
  }
  converted[[1]]
}

run_converter <- function(args) {
  output <- system2(converter, vapply(args, shQuote, character(1)), stdout = TRUE, stderr = TRUE)
  status <- attr(output, "status")
  if (!is.null(status) && status != 0L) {
    stop("pdftocairo failed: ", paste(output, collapse = "\n"))
  }
  invisible(output)
}

pdf_for_tool <- as_tool_path(exports$pdf)
svg_for_tool <- as_tool_path(exports$svg)
prefix <- file.path(output_dir, "Figure_1_workflow_v18")
prefix_for_tool <- as_tool_path(prefix)

run_converter(c("-svg", pdf_for_tool, svg_for_tool))
run_converter(c("-png", "-singlefile", "-r", "600", pdf_for_tool, prefix_for_tool))

ppm_converter <- Sys.getenv("PDFTOPPM", unset = "")
if (!nzchar(ppm_converter) && is_windows_binary) {
  sibling <- file.path(dirname(converter), "pdftoppm.exe")
  if (file.exists(sibling)) ppm_converter <- sibling
}
if (!nzchar(ppm_converter)) ppm_converter <- unname(Sys.which("pdftoppm"))
if (!nzchar(ppm_converter) || !file.exists(ppm_converter)) {
  stop("pdftoppm is required for the R-native baseline TIFF writer; set PDFTOPPM to its executable path.")
}

run_ppm_converter <- function(args) {
  output <- system2(ppm_converter, vapply(args, shQuote, character(1)), stdout = TRUE, stderr = TRUE)
  status <- attr(output, "status")
  if (!is.null(status) && status != 0L) {
    stop("pdftoppm failed: ", paste(output, collapse = "\n"))
  }
  invisible(output)
}

run_ppm_converter(c("-r", "600", "-singlefile", pdf_for_tool, prefix_for_tool))
generated_ppm <- paste0(prefix, ".ppm")

read_ppm_rgb <- function(path) {
  payload <- readBin(path, what = "raw", n = file.info(path)$size)
  cursor <- 1L
  whitespace <- as.raw(c(9L, 10L, 13L, 32L))

  next_token <- function() {
    while (cursor <= length(payload) && payload[[cursor]] %in% whitespace) cursor <<- cursor + 1L
    if (cursor > length(payload)) stop("Unexpected end of PPM header: ", path)
    if (payload[[cursor]] == as.raw(35L)) {
      while (cursor <= length(payload) && payload[[cursor]] != as.raw(10L)) cursor <<- cursor + 1L
      return(next_token())
    }
    start <- cursor
    while (cursor <= length(payload) && !(payload[[cursor]] %in% whitespace)) cursor <<- cursor + 1L
    rawToChar(payload[start:(cursor - 1L)])
  }

  magic <- next_token()
  width <- as.integer(next_token())
  height <- as.integer(next_token())
  max_value <- as.integer(next_token())
  if (magic != "P6" || max_value != 255L) stop("Expected an 8-bit binary RGB PPM export.")
  if (payload[[cursor]] == as.raw(13L) && payload[[cursor + 1L]] == as.raw(10L)) cursor <- cursor + 2L else cursor <- cursor + 1L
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

ppm_raster <- read_ppm_rgb(generated_ppm)
write_baseline_tiff(exports$tiff, ppm_raster, dpi = 600L)
unlink(generated_ppm)

png_dimensions <- function(path) {
  con <- file(path, "rb")
  on.exit(close(con), add = TRUE)
  signature <- readBin(con, "raw", n = 24)
  if (length(signature) != 24L || rawToChar(signature[2:4]) != "PNG") {
    stop("Invalid PNG signature: ", path)
  }
  unsigned <- function(x) ifelse(x < 0, x + 256, x)
  bytes <- unsigned(as.integer(signature))
  width <- sum(bytes[17:20] * 256^(3:0))
  height <- sum(bytes[21:24] * 256^(3:0))
  c(width = width, height = height)
}

dims <- png_dimensions(exports$png)
expected_dims <- round(c(width = figure_width_in, height = figure_height_in) * 600)
if (any(abs(dims - expected_dims) > 8)) {
  stop("Unexpected PNG dimensions: ", paste(dims, collapse = " x "))
}

info <- file.info(unlist(exports))
if (any(!info$isdir & info$size <= 1000)) {
  stop("One or more Figure 1 exports are unexpectedly small.")
}

qa <- data.frame(
  format = names(exports),
  path = unname(unlist(exports)),
  width_mm = figure_width_mm,
  height_mm = figure_height_mm,
  resolution_dpi = c(NA, NA, 600, 600),
  file_size_bytes = info$size,
  generated_by = "R grid/grDevices; pdftocairo format conversion",
  stringsAsFactors = FALSE
)
write.table(qa, qa_file, sep = "\t", row.names = FALSE, quote = FALSE, na = "vector")

cat("PASS: Figure 1 exported by R to SVG, PDF, PNG and TIFF at 183 x 114 mm.\n")
cat("PASS: PNG dimensions are ", dims[["width"]], " x ", dims[["height"]], " pixels at 600 dpi.\n", sep = "")
