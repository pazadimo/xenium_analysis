#!/usr/bin/env Rscript
# Xenium ROI comparisons (ALLIN / TUMOR / CONTROL) across High/Low risk slides
# Seurat version: same 23 scenarios as your Scanpy script.
#
# Outputs:
#   - per-comparison DE tables (CSV) under OUTDIR
#   - membership/cell-count summaries
#
# Dependencies (R):
#   install.packages(c("Seurat","SeuratObject","sf","dplyr","Matrix","data.table","hdf5r"))
# Optional (faster SCTransform):
#   install.packages("BiocManager"); BiocManager::install("glmGamPoi")
#
# Run:
#   Rscript xenium_roi_compare_seurat.R

suppressPackageStartupMessages({
  library(data.table)   # fread(), fwrite()
  library(Seurat)
  library(SeuratObject)
  library(sf)
  library(dplyr)
  library(Matrix)
})

# ----------------------------
# USER CONFIG
# ----------------------------
HIGH_SLIDE_DIR <- "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093658__Slide_1__20260123__200614"
LOW_SLIDE_DIR  <- "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093286__Slide_2__20260123__200614"

HIGH_GEOJSON <- "/Users/puriaazadimoghadam/Downloads/high_annotation.geojson"
LOW_GEOJSON  <- "/Users/puriaazadimoghadam/Downloads/Low_risk.geojson"

PIXEL_SIZE <- 0.2125           # microns / pixel
ANNOTATIONS_ARE_PIXELS <- TRUE # GeoJSON coords are pixels -> multiply by PIXEL_SIZE

OUTDIR <- "./xenium_roi_comparisons_out_seurat"
MIN_CELLS_PER_GROUP <- 15

# ----------------------------
# Helpers
# ----------------------------
find_first_existing <- function(paths) {
  for (p in paths) if (!is.null(p) && file.exists(p)) return(p)
  return(NULL)
}

parse_region_name <- function(name) {
  s <- trimws(as.character(name))
  s_norm <- gsub("-", "_", s)
  
  # find label token
  label_found <- NA_character_
  for (lab in c("ALLIN","Tumor","TUMOR","Control","CONTROL")) {
    if (grepl(paste0("(^|_)", lab, "($|_)"), s_norm, ignore.case = TRUE, perl = TRUE)) {
      label_found <- toupper(lab)
      break
    }
  }
  if (is.na(label_found)) {
    m <- regexpr("(ALLIN|TUMOR|CONTROL)$", s_norm, ignore.case = TRUE, perl = TRUE)
    if (m[1] != -1) label_found <- toupper(regmatches(s_norm, m))
    if (is.na(label_found)) stop(paste("Could not parse label from region name:", name))
  }
  
  label <- ifelse(label_found == "TUMOR", "TUMOR",
                  ifelse(label_found == "CONTROL", "CONTROL", "ALLIN"))
  
  # patient = prefix before first _LABEL
  pat_regex <- paste0("^(.*?)(?:_", label, ")(?:_|$)")
  m2 <- regexpr(pat_regex, s_norm, ignore.case = TRUE, perl = TRUE)
  
  if (m2[1] != -1) {
    patient <- sub(pat_regex, "\\1", s_norm, ignore.case = TRUE, perl = TRUE)
  } else {
    # maybe ends with label without underscore
    pat_regex2 <- paste0("^(.*?)(?:", label, ")$")
    m3 <- regexpr(pat_regex2, s_norm, ignore.case = TRUE, perl = TRUE)
    if (m3[1] == -1) stop(paste("Could not parse patient id from region name:", name))
    patient <- sub(pat_regex2, "\\1", s_norm, ignore.case = TRUE, perl = TRUE)
    patient <- sub("_+$", "", patient)
  }
  
  patient <- gsub("^_+|_+$", "", patient)
  patient <- gsub("__+", "_", patient)
  
  list(patient_id = patient, label = label)
}

load_regions <- function(geojson_path, pixel_size, annotations_are_pixels) {
  gdf <- st_read(geojson_path, quiet = TRUE)
  if (!("name" %in% colnames(gdf))) {
    stop(paste("GeoJSON missing 'name' field. Columns:", paste(colnames(gdf), collapse = ", ")))
  }
  
  parsed <- lapply(gdf$name, parse_region_name)
  gdf$patient_id <- vapply(parsed, `[[`, character(1), "patient_id")
  gdf$label      <- vapply(parsed, `[[`, character(1), "label")
  
  # Avoid st_transform(): many ROI geojsons have no CRS; treat as planar coords.
  if (annotations_are_pixels) {
    st_geometry(gdf) <- st_geometry(gdf) * pixel_size
  }
  gdf
}

load_xenium_seurat <- function(slide_dir) {
  # 1) cell metadata (centroids)
  cells_csv <- find_first_existing(c(
    file.path(slide_dir, "cells.csv.gz"),
    file.path(slide_dir, "cells.csv"),
    file.path(slide_dir, "cell_metadata.csv.gz"),
    file.path(slide_dir, "cell_metadata.csv")
  ))
  if (is.null(cells_csv)) stop(paste("Could not find cells.csv(.gz) in", slide_dir))
  
  cells <- data.table::fread(cells_csv)
  
  cand_x <- c("x_centroid","centroid_x","x","X","x_location")
  cand_y <- c("y_centroid","centroid_y","y","Y","y_location")
  xcol <- cand_x[cand_x %in% names(cells)][1]
  ycol <- cand_y[cand_y %in% names(cells)][1]
  if (is.na(xcol) || is.na(ycol)) {
    stop(paste("Could not find centroid columns in", cells_csv, "Columns:", paste(names(cells), collapse=", ")))
  }
  
  cand_id <- c("cell_id","barcode","cell","CellId","cellID")
  idcol <- cand_id[cand_id %in% names(cells)][1]
  if (is.na(idcol)) idcol <- names(cells)[1]
  
  cells_df <- as.data.frame(cells[, c(idcol, xcol, ycol), with = FALSE])
  colnames(cells_df) <- c("cell_id","x","y")
  cells_df$cell_id <- as.character(cells_df$cell_id)
  
  # 2) expression matrix (H5)
  h5 <- find_first_existing(c(
    file.path(slide_dir, "cell_feature_matrix.h5"),
    file.path(slide_dir, "cell_feature_matrix", "filtered_feature_bc_matrix.h5"),
    file.path(slide_dir, "cell_feature_matrix", "raw_feature_bc_matrix.h5")
  ))
  if (is.null(h5)) stop(paste("Could not find expression .h5 in", slide_dir))
  
  counts <- Read10X_h5(h5)
  
  # Xenium/10x may store multiple modalities -> list
  if (is.list(counts)) {
    message("Genome matrix has multiple modalities, selecting Gene Expression if available ...")
    if ("Gene Expression" %in% names(counts)) {
      counts <- counts[["Gene Expression"]]
    } else {
      message(sprintf("[WARN] Modalities found: %s; using first entry.", paste(names(counts), collapse=", ")))
      counts <- counts[[1]]
    }
  }
  
  barcodes <- colnames(counts)
  meta <- cells_df %>% dplyr::filter(cell_id %in% barcodes)
  
  if (nrow(meta) < 0.5 * length(barcodes)) {
    message(sprintf("[WARN] Only matched %d / %d cells between expression and cells.csv. Check ID columns.",
                    nrow(meta), length(barcodes)))
  }
  
  # subset counts to matched cells and order to meta
  counts <- counts[, meta$cell_id, drop = FALSE]
  rownames(meta) <- meta$cell_id
  
  so <- CreateSeuratObject(counts = counts, meta.data = meta)
  so
}

unions_for_slide <- function(gdf) {
  out <- list()
  for (lab in c("ALLIN","TUMOR","CONTROL")) {
    polys <- gdf %>% filter(label == lab)
    out[[lab]] <- if (nrow(polys) > 0) st_union(polys) else NULL
  }
  out[["ALLIN_OR_TUMOR"]] <- {
    polys <- gdf %>% filter(label %in% c("ALLIN","TUMOR"))
    if (nrow(polys) > 0) st_union(polys) else NULL
  }
  out[["ALLIN_OR_TUMOR_OR_CONTROL"]] <- if (nrow(gdf) > 0) st_union(gdf) else NULL
  out
}

unions_for_patient <- function(gdf) {
  patients <- sort(unique(gdf$patient_id))
  out <- list()
  for (pid in patients) {
    for (lab in c("ALLIN","TUMOR","CONTROL","ALLIN_OR_TUMOR")) {
      polys <- if (lab == "ALLIN_OR_TUMOR") {
        gdf %>% filter(patient_id == pid, label %in% c("ALLIN","TUMOR"))
      } else {
        gdf %>% filter(patient_id == pid, label == lab)
      }
      key <- paste(pid, lab, sep = "||")
      out[[key]] <- if (nrow(polys) > 0) st_union(polys) else NULL
    }
  }
  list(patients = patients, unions = out)
}

subset_by_union <- function(so, union_geom) {
  if (is.null(union_geom)) return(subset(so, cells = character(0)))
  
  pts <- st_as_sf(
    data.frame(cell_id = rownames(so@meta.data), x = so@meta.data$x, y = so@meta.data$y),
    coords = c("x","y")
  )
  st_crs(pts) <- st_crs(union_geom) # often NA; still fine for planar within
  
  inside <- st_within(pts, union_geom, sparse = FALSE)[, 1]
  subset(so, cells = pts$cell_id[inside])
}

# ---- CRITICAL FIX: drop zero-UMI cells before SCTransform
drop_zero_umi_cells <- function(so) {
  counts <- GetAssayData(so, assay = "RNA", slot = "counts")
  umi <- Matrix::colSums(counts)
  
  keep <- (umi > 0) & is.finite(umi) & !is.na(umi)
  if (any(!keep)) {
    message(sprintf("[FILTER] Dropping %d / %d cells with zero/invalid UMI",
                    sum(!keep), length(keep)))
  }
  subset(so, cells = colnames(counts)[keep])
}

prep_for_de <- function(so) {
  so <- drop_zero_umi_cells(so)
  if (ncol(so) == 0) return(so)
  so <- SCTransform(so, assay = "RNA", verbose = FALSE)
  so
}

run_de <- function(so_a, so_b, label_a, label_b, out_csv) {
  if (ncol(so_a) < MIN_CELLS_PER_GROUP || ncol(so_b) < MIN_CELLS_PER_GROUP) {
    message(sprintf("[SKIP] %s vs %s: too few cells (%d, %d)", label_a, label_b, ncol(so_a), ncol(so_b)))
    return(NULL)
  }
  
  so_a <- prep_for_de(so_a)
  so_b <- prep_for_de(so_b)
  
  if (ncol(so_a) < MIN_CELLS_PER_GROUP || ncol(so_b) < MIN_CELLS_PER_GROUP) {
    message(sprintf("[SKIP] %s vs %s after filtering: too few cells (%d, %d)", label_a, label_b, ncol(so_a), ncol(so_b)))
    return(NULL)
  }
  
  so_a$group <- label_a
  so_b$group <- label_b
  
  comb <- merge(so_a, so_b)
  
  DefaultAssay(comb) <- "SCT"
  comb <- PrepSCTFindMarkers(comb)
  Idents(comb) <- comb$group
  
  res <- FindMarkers(
    comb,
    ident.1 = label_a,
    ident.2 = label_b,
    test.use = "wilcox",
    logfc.threshold = 0,
    min.pct = 0
  )
  
  res$gene <- rownames(res)
  res <- res %>% dplyr::select(gene, everything())
  
  dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
  data.table::fwrite(as.data.table(res), out_csv)
  res
}

run_within_slide <- function(slide_name, so, gdf, u, up) {
  slide_out <- file.path(OUTDIR, slide_name)
  dir.create(slide_out, recursive = TRUE, showWarnings = FALSE)
  
  # 1) ALLIN vs Control
  run_de(
    subset_by_union(so, u[["ALLIN"]]),
    subset_by_union(so, u[["CONTROL"]]),
    "ALLIN", "CONTROL",
    file.path(slide_out, "1_ALLIN_vs_CONTROL.csv")
  )
  
  # 2) Tumor vs Control
  run_de(
    subset_by_union(so, u[["TUMOR"]]),
    subset_by_union(so, u[["CONTROL"]]),
    "TUMOR", "CONTROL",
    file.path(slide_out, "2_TUMOR_vs_CONTROL.csv")
  )
  
  # 3) (ALLIN + Tumor) vs Control
  run_de(
    subset_by_union(so, u[["ALLIN_OR_TUMOR"]]),
    subset_by_union(so, u[["CONTROL"]]),
    "ALLIN_OR_TUMOR", "CONTROL",
    file.path(slide_out, "3_ALLIN_OR_TUMOR_vs_CONTROL.csv")
  )
  
  # 4–6) Per-patient vs that patient's control
  per_patient_dir <- file.path(slide_out, "per_patient")
  dir.create(per_patient_dir, recursive = TRUE, showWarnings = FALSE)
  
  patients <- up$patients
  unions <- up$unions
  
  rows <- list()
  for (pid in patients) {
    key_allin <- paste(pid, "ALLIN", sep="||")
    key_tumor <- paste(pid, "TUMOR", sep="||")
    key_ctrl  <- paste(pid, "CONTROL", sep="||")
    key_union <- paste(pid, "ALLIN_OR_TUMOR", sep="||")
    
    s_allin <- subset_by_union(so, unions[[key_allin]])
    s_tumor <- subset_by_union(so, unions[[key_tumor]])
    s_ctrl  <- subset_by_union(so, unions[[key_ctrl]])
    s_union <- subset_by_union(so, unions[[key_union]])
    
    rows[[length(rows)+1]] <- data.frame(
      patient_id = pid,
      n_allin = ncol(s_allin),
      n_tumor = ncol(s_tumor),
      n_ctrl  = ncol(s_ctrl),
      n_allin_or_tumor = ncol(s_union)
    )
    
    run_de(s_allin, s_ctrl, paste0(pid,"_ALLIN"), paste0(pid,"_CONTROL"),
           file.path(per_patient_dir, paste0("4_",pid,"_ALLIN_vs_CONTROL.csv")))
    run_de(s_tumor, s_ctrl, paste0(pid,"_TUMOR"), paste0(pid,"_CONTROL"),
           file.path(per_patient_dir, paste0("5_",pid,"_TUMOR_vs_CONTROL.csv")))
    run_de(s_union, s_ctrl, paste0(pid,"_ALLIN_OR_TUMOR"), paste0(pid,"_CONTROL"),
           file.path(per_patient_dir, paste0("6_",pid,"_ALLIN_OR_TUMOR_vs_CONTROL.csv")))
  }
  
  data.table::fwrite(data.table::rbindlist(rows), file.path(per_patient_dir, "patient_cell_counts.csv"))
}

# ----------------------------
# Main
# ----------------------------
dir.create(OUTDIR, recursive = TRUE, showWarnings = FALSE)

message("Loading Xenium outputs ...")
so_high <- load_xenium_seurat(HIGH_SLIDE_DIR)
so_low  <- load_xenium_seurat(LOW_SLIDE_DIR)

message("Loading GeoJSON annotations ...")
gdf_high <- load_regions(HIGH_GEOJSON, PIXEL_SIZE, ANNOTATIONS_ARE_PIXELS)
gdf_low  <- load_regions(LOW_GEOJSON,  PIXEL_SIZE, ANNOTATIONS_ARE_PIXELS)

u_high <- unions_for_slide(gdf_high)
u_low  <- unions_for_slide(gdf_low)

up_high <- unions_for_patient(gdf_high)
up_low  <- unions_for_patient(gdf_low)

message("Running comparisons 1–6 (within each slide) ...")
run_within_slide("high_risk_slide", so_high, gdf_high, u_high, up_high)
run_within_slide("low_risk_slide",  so_low,  gdf_low,  u_low,  up_low)

message("Running comparisons 7–10 (high vs low label-specific) ...")
run_de(
  subset_by_union(so_high, u_high[["ALLIN"]]),
  subset_by_union(so_low,  u_low[["ALLIN"]]),
  "HIGH_ALLIN", "LOW_ALLIN",
  file.path(OUTDIR, "7_HIGH_ALLIN_vs_LOW_ALLIN.csv")
)
run_de(
  subset_by_union(so_high, u_high[["TUMOR"]]),
  subset_by_union(so_low,  u_low[["TUMOR"]]),
  "HIGH_TUMOR", "LOW_TUMOR",
  file.path(OUTDIR, "8_HIGH_TUMOR_vs_LOW_TUMOR.csv")
)
run_de(
  subset_by_union(so_high, u_high[["ALLIN"]]),
  subset_by_union(so_low,  u_low[["TUMOR"]]),
  "HIGH_ALLIN", "LOW_TUMOR",
  file.path(OUTDIR, "9_HIGH_ALLIN_vs_LOW_TUMOR.csv")
)
run_de(
  subset_by_union(so_high, u_high[["TUMOR"]]),
  subset_by_union(so_low,  u_low[["ALLIN"]]),
  "HIGH_TUMOR", "LOW_ALLIN",
  file.path(OUTDIR, "10_HIGH_TUMOR_vs_LOW_ALLIN.csv")
)

# 11–22 location pointer
data.table::fwrite(
  data.table(note = c(
    "Comparisons 11–16 are saved under ./xenium_roi_comparisons_out_seurat/high_risk_slide/",
    "Comparisons 17–22 are saved under ./xenium_roi_comparisons_out_seurat/low_risk_slide/"
  )),
  file.path(OUTDIR, "11_to_22_locations.csv")
)

message("Running comparison 23 (all labeled regions high vs low) ...")
run_de(
  subset_by_union(so_high, u_high[["ALLIN_OR_TUMOR_OR_CONTROL"]]),
  subset_by_union(so_low,  u_low[["ALLIN_OR_TUMOR_OR_CONTROL"]]),
  "HIGH_ALL_LABELED", "LOW_ALL_LABELED",
  file.path(OUTDIR, "23_HIGH_all_labeled_vs_LOW_all_labeled.csv")
)

# Summary counts
summarize_counts <- function(slide_name, so, u) {
  data.frame(
    slide = slide_name,
    n_cells_total = ncol(so),
    n_ALLIN = ncol(subset_by_union(so, u[["ALLIN"]])),
    n_TUMOR = ncol(subset_by_union(so, u[["TUMOR"]])),
    n_CONTROL = ncol(subset_by_union(so, u[["CONTROL"]])),
    n_ALLIN_OR_TUMOR = ncol(subset_by_union(so, u[["ALLIN_OR_TUMOR"]])),
    n_ALL_LABELED = ncol(subset_by_union(so, u[["ALLIN_OR_TUMOR_OR_CONTROL"]]))
  )
}

summary <- rbind(
  summarize_counts("high_risk_slide", so_high, u_high),
  summarize_counts("low_risk_slide",  so_low,  u_low)
)
data.table::fwrite(as.data.table(summary), file.path(OUTDIR, "cell_count_summary.csv"))

message(paste0("\nDone. Outputs written to: ", normalizePath(OUTDIR)))
