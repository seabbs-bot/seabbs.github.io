# `check_draws.R` for the Gaussian process fit of `fit-gp.R`: five draws of
# its parameters with Rt, infections and reports recomputed at full
# precision, written to `results-gp/check_draws.csv`.
#
#   Rscript check_draws-gp.R
src <- readLines("check_draws.R")
swap <- function(src, old, new, n = 1) {
  hit <- grepl(old, src, fixed = TRUE)
  stopifnot(sum(hit) == n)
  src[hit] <- gsub(old, new, src[hit], fixed = TRUE)
  src
}
src <- swap(src, '"fit/fit.rds"', '"results-gp/fit.rds"')
src <- swap(src, '"fit/stan_data.rds"', '"results-gp/stan_data.rds"')
src <- swap(src, '"state_rw_steps"', '"state_gp_eta"')
src <- swap(src, "state_rw_steps = \"vector[n_rw_knots]\"",
  "state_gp_eta = \"vector[sum(gp_n_coef)]\"")
src <- swap(src, '"fit", "stan_check"', '"fit", "stan_check_gp"')
src <- swap(src, '"../data/check_draws.csv"', '"results-gp/check_draws.csv"')
eval(parse(text = src))
