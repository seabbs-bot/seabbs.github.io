# The Rt model of a run and where its results go, shared by `fit.R` and
# `check_draws.R`. `EPINOW2_RT=gp` (the default) fits EpiNow2's default
# Gaussian process on Rt and `EPINOW2_RT=rw` a random walk with a step every
# `EPINOW2_RW` days (default 7).
rt_model <- Sys.getenv("EPINOW2_RT", "gp")
stopifnot(rt_model %in% c("gp", "rw"))
rw_days <- if (rt_model == "rw") {
  as.integer(Sys.getenv("EPINOW2_RW", "7"))
} else {
  0L
}
# The default run writes `results/`, a random walk `results-rw<days>/`.
out <- Sys.getenv("EPINOW2_OUT", if (rt_model == "gp") {
  "results"
} else {
  paste0("results-rw", rw_days)
})
# The Wren model reads its data from ../data, so only the default run
# writes there; other runs keep their inputs with their results.
data_dir <- if (out == "results") "../data" else out
# The fit object of each run, which is not tracked.
fit_dir <- file.path("fit", out)
# The latent state each Rt model samples.
state <- if (rt_model == "gp") "state_gp_eta" else "state_rw_steps"
# The Rt prior on the first day, by its mean and sd as EpiNow2 takes it.
rt_prior <- list(mean = 2, sd = 0.1)
