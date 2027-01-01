# Install runtime dependencies into a project-local library; no global changes.
# Run from the analysis directory: Rscript --vanilla scripts/install_r_get.R
library_path <- file.path(getwd(), ".r-library")
dir.create(library_path, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(library_path, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"), timeout = 600)
if (!requireNamespace("GET", quietly = TRUE)) {
  install.packages("GET", lib = library_path, dependencies = NA, type = "binary")
}
if (!requireNamespace("GET", quietly = TRUE)) stop("GET installation did not complete.")
cat(R.version.string, "\nGET version:", as.character(packageVersion("GET")),
    "\nGET path:", find.package("GET"), "\n")
