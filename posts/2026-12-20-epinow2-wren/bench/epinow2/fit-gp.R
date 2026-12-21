# Fit EpiNow2 with its default Gaussian process on Rt in place of the weekly
# random walk: `fit.R` with `gp = gp_opts()` and `rw = 0`, everything else
# unchanged. Writes to `results-gp/` and leaves `results/` and `../data/`
# alone.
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
# Data, inits and the fit object go to the results folder, not `../data/`.
src <- swap(src, '"../data/cases.csv"', 'file.path(out, "cases.csv")')
src <- swap(src, '"../data/stan_inits.json"',
  'file.path(out, "stan_inits.json")')
src <- swap(src, '"../data/stan_data.json"',
  'file.path(out, "stan_data.json")')
src <- swap(src, '"fit/fit.rds"', 'file.path(out, "fit.rds")')
src <- swap(src, '"fit/stan_data.rds"', 'file.path(out, "stan_data.rds")')
src <- swap(src, '"fit/opts.rds"', 'file.path(out, "opts.rds")')
Sys.setenv(EPINOW2_RW = "0", EPINOW2_OUT = "results-gp")
eval(parse(text = src))
