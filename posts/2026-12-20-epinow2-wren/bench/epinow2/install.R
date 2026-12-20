# Install EpiNow2 from GitHub main at a pinned commit into a local library.
# Run from this folder with `Rscript install.R`.
# Dependencies come from the user library (see versions.txt for the
# versions used). Only EpiNow2 goes into ./library.
sha <- "13fdbce63f4a231018dadd6651ec161b5b16d642"
lib <- file.path(getwd(), "library")
dir.create(lib, showWarnings = FALSE)
Sys.setenv(MAKEFLAGS = "-j8")
remotes::install_github(
  paste0("epiforecasts/EpiNow2@", sha),
  lib = lib, dependencies = FALSE, upgrade = "never", force = TRUE
)
