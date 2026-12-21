# Write check_draws.csv for an exact cross-check of the Wren model, to
# ../data for the default fit and to the results folder of other fits.
# Run from this folder with `Rscript check_draws.R` after `Rscript fit.R`,
# with the same `EPINOW2_RT` and `EPINOW2_RW` (see `settings.R`).
# CmdStan saves draws to 6 significant figures, so the transformed
# quantities in the fit do not match the saved parameters to 1e-8. We take
# five draws of the parameters and recompute the transformed quantities from
# exactly those values with standalone generated quantities at full
# precision.
.libPaths(c(file.path(getwd(), "library"), .libPaths()))
suppressPackageStartupMessages({
  library(EpiNow2)
  library(posterior)
  library(data.table)
})
source("settings.R")
fit <- readRDS(file.path(fit_dir, "fit.rds"))
stan_data <- readRDS(file.path(fit_dir, "stan_data.rds"))
pars <- c(
  "params", "initial_infections", "delay_params", "day_of_week_simplex",
  state
)
keep <- c(1, 500, 1000, 1500, 2000)
fitted <- subset_draws(
  merge_chains(fit$draws(pars)), draw = keep
)
# The rounded simplex no longer sums to 1 within Stan's tolerance
dow <- grep("^day_of_week_simplex", variables(fitted), value = TRUE)
m <- unclass(as_draws_matrix(fitted))
m[, dow] <- m[, dow] / rowSums(m[, dow])
fitted <- as_draws_matrix(m)
# Standalone generated quantities only return the generated quantities, so
# we compile a copy of the pinned model that also outputs the parameters and
# transformed parameters as generated quantities (prefixed `chk_`).
src <- system.file("stan", package = "EpiNow2")
chk_dir <- file.path(getwd(), fit_dir, "stan_check")
unlink(chk_dir, recursive = TRUE)
dir.create(chk_dir, recursive = TRUE)
invisible(file.copy(
  list.files(src, full.names = TRUE), chk_dir, recursive = TRUE
))
chk <- c(pars, "R", "infections", "reports", "obs_reports")
types <- c(
  params = "vector[n_params_variable]",
  initial_infections = "array[estimate_r] real",
  delay_params = "vector[delay_params_length]",
  day_of_week_simplex = "vector[week_effect]",
  state_rw_steps = "vector[n_rw_knots]",
  state_gp_eta = "vector[sum(gp_n_coef)]",
  R = "vector[estimate_r > 0 ? ot_h : 0]",
  infections = "vector[t]",
  reports = "vector[ot_h]",
  obs_reports = "vector[ot]"
)
extra <- sprintf("  %s chk_%s = %s;", types[chk], chk, chk)
stan_file <- file.path(chk_dir, "estimate_infections.stan")
lines <- readLines(stan_file)
last <- max(which(lines == "}"))
lines <- c(lines[seq_len(last - 1)], extra, lines[last:length(lines)])
writeLines(lines, stan_file)
model <- epinow2_cmdstan_model(dir = chk_dir)
gq <- model$generate_quantities(
  fitted_params = fitted, data = stan_data, seed = 1, sig_figs = 18
)
checked <- as.data.table(gq$draws(paste0("chk_", chk), format = "draws_df"))
checked[, c(".chain", ".iteration", ".draw") := NULL]
setnames(checked, sub("^chk_", "", names(checked)))
checked[, draw := keep]
setcolorder(checked, "draw")
fwrite(checked, file.path(data_dir, "check_draws.csv"))
