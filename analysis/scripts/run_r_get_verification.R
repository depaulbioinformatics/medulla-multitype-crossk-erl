# Independent R GET verification. Run from the analysis directory:
# Rscript --vanilla scripts/run_r_get_verification.R
# Add --binary for exact IEEE-754 inputs prepared by prepare_r_get_binary_inputs.py.
library_path <- file.path(getwd(), ".r-library")
if (dir.exists(library_path)) .libPaths(c(library_path, .libPaths()))
if (!requireNamespace("GET", quietly = TRUE)) {
  stop("GET unavailable. Run Rscript --vanilla scripts/install_r_get.R first.")
}
input_root <- "../results/verification/r_get"
binary <- "--binary" %in% commandArgs(trailingOnly = TRUE)
root <- if (binary) file.path(input_root, "binary_exact") else input_root
dir.create(root, showWarnings = FALSE)
options(digits = 17)

main <- function() {
  started <- format(Sys.time(), tz = "UTC", usetz = TRUE)
  run_status <- "FAILED_OR_INTERRUPTED"
  metadata <- function(status) data.frame(
    status = status, started_utc = started,
    recorded_utc = format(Sys.time(), tz = "UTC", usetz = TRUE),
    R_version = R.version.string, GET_version = as.character(utils::packageVersion("GET")),
    GET_path = find.package("GET"), alpha = .05, type = "erl", alternative = "two.sided",
    p_tolerance = 1e-12, band_tolerance = 1e-10,
    input_format = if (binary) "little_endian_float64" else "decimal_CSV")
  write.csv(metadata("RUNNING"), file.path(root, "R_GET_run_metadata.csv"), row.names = FALSE)
  on.exit({
    write.csv(metadata(run_status), file.path(root, "R_GET_run_metadata.csv"), row.names = FALSE)
    writeLines(c(paste("GET version:", as.character(utils::packageVersion("GET"))),
                 paste("Executed:", started), capture.output(sessionInfo())),
               file.path(root, "R_GET_session_info.txt"))
  }, add = TRUE)
  manifest_path <- file.path(input_root, "case_manifest.csv")
  manifest <- read.csv(manifest_path)
  stopifnot(nrow(manifest) == 15L, !anyDuplicated(manifest$case))
  results <- vector("list", nrow(manifest))
  detail_dir <- file.path(root, "execution_details")
  dir.create(detail_dir, showWarnings = FALSE)
  inputs <- c(manifest_path, "scripts/run_r_get_verification.R")
  precision <- vector("list", nrow(manifest))
  for (i in seq_len(nrow(manifest))) {
    item <- manifest[i, ]
    curve_path <- file.path(input_root, paste0(item$case, "_curves.csv"))
    band_path <- file.path(input_root, paste0(item$case, "_reference_bands.csv"))
    inputs <- c(inputs, curve_path, band_path)
    curves <- as.matrix(read.csv(curve_path, header = FALSE))
    if (binary) {
      csv_curves <- curves
      binary_path <- file.path(input_root, "exact_inputs", paste0(item$case, "_curves.f64"))
      inputs <- c(inputs, binary_path)
      stopifnot(file.info(binary_path)$size == item$curves * item$radii * 8)
      values <- readBin(binary_path, what = "double", n = item$curves * item$radii, size = 8, endian = "little")
      stopifnot(length(values) == item$curves * item$radii)
      curves <- matrix(values, nrow = item$curves, ncol = item$radii, byrow = TRUE)
      precision[[i]] <- data.frame(case = item$case, differing_CSV_entries = sum(csv_curves != curves),
                                   max_CSV_absolute_error = max(abs(csv_curves-curves)))
      writeBin(as.double(t(curves)), file.path(detail_dir, paste0(item$case, "_binary_readback.f64")), size = 8, endian = "little")
      writeBin(as.double(t(csv_curves)), file.path(detail_dir, paste0(item$case, "_CSV_readback.f64")), size = 8, endian = "little")
    }
    bands <- read.csv(band_path)
    stopifnot(identical(dim(curves), c(as.integer(item$curves), as.integer(item$radii))),
              all(is.finite(curves)), nrow(bands) == item$radii,
              all(is.finite(as.matrix(bands))), all(diff(bands$radius) > 0))
    cs <- GET::create_curve_set(list(r = bands$radius, obs = curves[1, ], sim_m = t(curves[-1, , drop = FALSE])))
    test <- GET::global_envelope_test(cs, typeone = "fwer", type = "erl", alpha = 0.05, alternative = "two.sided")
    actual_p <- as.numeric(attr(test, "p"))
    scores <- as.numeric(attr(test, "M"))
    critical <- as.numeric(attr(test, "M_alpha"))
    stopifnot(length(actual_p) == 1L, is.finite(actual_p), actual_p >= 0, actual_p <= 1,
              length(scores) == nrow(curves), all(is.finite(scores)),
              length(critical) == 1L, is.finite(critical),
              length(test$lo) == ncol(curves), length(test$hi) == ncol(curves),
              all(is.finite(test$lo)), all(is.finite(test$hi)), all(test$lo <= test$hi))
    lower_error <- max(abs(test$lo - bands$lower))
    upper_error <- max(abs(test$hi - bands$upper))
    p_error <- abs(actual_p - item$expected_p)
    pass <- p_error < 1e-12 && lower_error < 1e-10 && upper_error < 1e-10
    results[[i]] <- data.frame(case = item$case, expected_p = item$expected_p, GET_p = actual_p,
                               p_absolute_error = p_error, lower_max_error = lower_error,
                               upper_max_error = upper_error, GET_observed_ordering_score = scores[1],
                               GET_critical_score = critical, GET_retained_curves = sum(scores >= critical),
                               conservative_reject = actual_p <= .05, pass = pass)
    write.csv(data.frame(curve_index = seq_len(nrow(curves))-1L, GET_ordering_score = scores,
                         GET_retained = scores >= critical),
              file.path(detail_dir, paste0(item$case, "_GET_ordering.csv")), row.names = FALSE)
    write.csv(data.frame(radius = test$r, observed = test$obs, lower = test$lo, upper = test$hi),
              file.path(detail_dir, paste0(item$case, "_GET_bands.csv")), row.names = FALSE)
    saveRDS(test, file.path(detail_dir, paste0(item$case, "_GET_result.rds")))
    cat(sprintf("[%d/%d] %s: p=%.12g, pass=%s\n", i, nrow(manifest), item$case, actual_p, pass))
  }
  answer <- do.call(rbind, results)
  write.csv(answer, file.path(root, "R_GET_execution_results.csv"), row.names = FALSE)
  if (binary) write.csv(do.call(rbind, precision), file.path(root, "CSV_precision_diagnostics.csv"), row.names = FALSE)

  # Independent R check of the complete 10,440-pair BH/BY calculation.
  census_path <- "../data/validation_inputs/pairwise_inference_999_shifts.csv"
  inputs <- c(inputs, census_path)
  census <- read.csv(census_path)
  stopifnot(nrow(census) == 10440L, all(is.finite(census$conservative_erl_p_v2)),
            all(census$conservative_erl_p_v2 >= 0 & census$conservative_erl_p_v2 <= 1))
  bh <- stats::p.adjust(census$conservative_erl_p_v2, method = "BH")
  by <- stats::p.adjust(census$conservative_erl_p_v2, method = "BY")
  mt <- data.frame(cluster_A = census$cluster_A, cluster_B = census$cluster_B,
                   R_BH = bh, R_BY = by, BH_abs_error = abs(bh-census$bh_adjusted_v2),
                   BY_abs_error = abs(by-census$by_adjusted_v2))
  mt$pass <- mt$BH_abs_error < 1e-12 & mt$BY_abs_error < 1e-12
  write.csv(mt, file.path(root, "R_multiple_testing_all_pairs.csv"), row.names = FALSE)
  hashes <- tools::md5sum(inputs)
  write.csv(data.frame(path = names(hashes), md5 = unname(hashes)),
            file.path(root, "R_GET_execution_inputs_md5.csv"), row.names = FALSE)
  packages <- as.data.frame(utils::installed.packages())
  write.csv(packages[, c("Package", "Version", "Built")],
            file.path(root, "R_GET_installed_packages.csv"), row.names = FALSE)
  functions <- c("individual_global_envelope_test", "estimate_p_value", "critical", "individual_central_region")
  writeLines(unlist(lapply(functions, function(name) c(paste("#", name),
              capture.output(print(get(name, envir = asNamespace("GET"))))))),
             file.path(root, "R_GET_installed_semantics.txt"))
  if (!all(answer$pass) || !all(mt$pass)) stop("R disagreement: inspect results; do not change Python to force agreement.")
  run_status <- "PASS"
  cat("All 15 ERL cases and 10,440 BH/BY comparisons passed.\n")
}
main()
