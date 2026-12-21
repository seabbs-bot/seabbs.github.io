# Fit EpiNow2 with its default Gaussian process on Rt in place of the weekly
# random walk: `fit.R` with `gp = gp_opts()` and `rw = 0`, everything else
# unchanged. Writes to `results-gp/` (or `EPINOW2_OUT`) and leaves
# `results/` and `../data/` alone.
#
#   Rscript fit-gp.R
src <- readLines("fit.R")
swap <- function(src, old, new, n = 1) {
  hit <- grepl(old, src, fixed = TRUE)
  stopifnot(sum(hit) == n)
  src[hit] <- gsub(old, new, src[hit], fixed = TRUE)
  src
}
src <- swap(src, "gp = NULL,", "gp = gp_opts(),")
# The fit object goes to the results folder too. `fit.R` already writes the
# data and inits there for any run but the default one.
src <- swap(src, '"fit/fit.rds"', 'file.path(out, "fit.rds")')
src <- swap(src, '"fit/stan_data.rds"', 'file.path(out, "stan_data.rds")')
src <- swap(src, '"fit/opts.rds"', 'file.path(out, "opts.rds")')
# EPINOW2_METRIC=dense_e with EPINOW2_OUT=results-gp-dense gives the dense
# metric fit.
Sys.setenv(EPINOW2_RW = "0",
  EPINOW2_OUT = Sys.getenv("EPINOW2_OUT", "results-gp"))
eval(parse(text = src))
