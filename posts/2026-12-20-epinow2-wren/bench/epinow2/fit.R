# Fit the EpiNow2 baseline with cmdstanr and export summaries.
# Run from this folder with `Rscript fit.R` after `Rscript install.R`.
# `EPINOW2_RT=rw EPINOW2_RW=7 Rscript fit.R` fits a weekly random walk on Rt
# in place of the default Gaussian process (see `settings.R`).
.libPaths(c(file.path(getwd(), "library"), .libPaths()))
suppressPackageStartupMessages({
  library(EpiNow2)
  library(data.table)
  library(posterior)
})
stopifnot(
  packageDescription("EpiNow2")$RemoteSha ==
    "13fdbce63f4a231018dadd6651ec161b5b16d642"
)
# `EPINOW2_SEED` sets another seed. Give it a folder with `EPINOW2_OUT`.
seed <- as.integer(Sys.getenv("EPINOW2_SEED", 20261220))
set.seed(seed)
source("settings.R")
dir.create(out, showWarnings = FALSE)
dir.create(fit_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(data_dir, showWarnings = FALSE)

# Patch a bug on main --------------------------------------------------------
# create_stan_delays() looks up the `weight_prior` attribute with
# `delays[parametric]`, where `parametric` indexes the flattened delays.
# With a composite delay (incubation + reporting) and truncation there are
# four flat delays but three option objects, so this errors (and in other
# set-ups it misaligns the weights). We index the option object of each flat
# delay instead, which is what the code intends.
patch_delay_weights <- function() {
  src <- deparse(EpiNow2:::create_stan_delays)
  old <- "vapply(delays[parametric], attr"
  new <- "vapply(rep(delays, type_n)[parametric], attr"
  hit <- grep(old, src, fixed = TRUE)
  stopifnot(length(hit) == 1)
  src[hit] <- sub(old, new, src[hit], fixed = TRUE)
  fixed <- eval(parse(text = src))
  environment(fixed) <- asNamespace("EpiNow2")
  assignInNamespace("create_stan_delays", fixed, ns = "EpiNow2")
}
patch_delay_weights()

# Data: the last 120 days of the Italian example ---------------------------
cases <- tail(as.data.table(example_confirmed), 120)
fwrite(cases, file.path(data_dir, "cases.csv"))

# Model ---------------------------------------------------------------------
generation_time <- gt_opts(example_generation_time)
delays <- delay_opts(example_incubation_period + example_reporting_delay)
# Uncertain right truncation in the style of the EpiNow2 prior choice guide
# (the estimate_truncation() output it shows), with a 10-day maximum.
truncation <- trunc_opts(
  LogNormal(meanlog = Normal(0.9, 0.1), sdlog = Normal(0.6, 0.1), max = 10)
)
# EpiNow2's default Gaussian process on Rt, or a random walk in its place
# (`rw_days` is 0 for the Gaussian process). Susceptible depletion over the
# whole time series, with a prior on the population.
rt <- rt_opts(
  prior = LogNormal(mean = rt_prior$mean, sd = rt_prior$sd), rw = rw_days,
  pop = Normal(mean = pop_prior$mean, sd = pop_prior$sd), pop_period = "all"
)
gp <- if (rt_model == "gp") gp_opts() else NULL
obs <- obs_opts(scale = Normal(mean = 0.4, sd = 0.05))

# Compile outside the timed region
model <- epinow2_cmdstan_model()
# EPINOW2_SAMPLES sets the total kept draws and EPINOW2_WARMUP the warmup
# per chain: EpiNow2's defaults of 2000 and 500, except for the daily random
# walk, which needs 8000 and 1000.
daily <- rw_days == 1
samples <- as.integer(Sys.getenv("EPINOW2_SAMPLES", if (daily) 8000 else 2000))
warmup <- as.integer(Sys.getenv("EPINOW2_WARMUP", if (daily) 1000 else 500))
stan <- stan_opts(
  object = model, cores = 4, seed = seed, samples = samples, warmup = warmup
)

load <- as.numeric(strsplit(
  system("sysctl -n vm.loadavg", intern = TRUE), " "
)[[1]][2])
wall <- system.time(
  est <- estimate_infections(
    cases,
    generation_time = generation_time,
    delays = delays,
    truncation = truncation,
    rt = rt,
    gp = gp,
    obs = obs,
    forecast = NULL,
    stan = stan,
    verbose = FALSE
  )
)[["elapsed"]]

fit <- est$fit
fit$save_object(file.path(fit_dir, "fit.rds"))
saveRDS(est$args, file.path(fit_dir, "stan_data.rds"))
jsonlite::write_json(
  fit$init(), file.path(data_dir, "stan_inits.json"),
  auto_unbox = TRUE, digits = NA, pretty = TRUE
)
jsonlite::write_json(
  est$args, file.path(data_dir, "stan_data.json"),
  auto_unbox = TRUE, digits = NA, pretty = TRUE
)
saveRDS(
  list(
    generation_time = generation_time, delays = delays,
    truncation = truncation, rt = rt, gp = gp, obs = obs,
    stan = stan[setdiff(names(stan), "object")]
  ),
  file.path(fit_dir, "opts.rds")
)

# Summaries -----------------------------------------------------------------
args <- est$args
st <- args$seeding_time
ot <- args$t - st - args$horizon
obs_dates <- cases$date
all_dates <- seq(min(obs_dates) - st, max(obs_dates), by = "day")

draws <- fit$draws(format = "draws_df")
qs <- function(x) {
  quantile(x, c(0.05, 0.25, 0.5, 0.75, 0.95), names = FALSE)
}
summarise_vec <- function(var, dates) {
  sub <- subset_draws(draws, variable = var)
  m <- as_draws_matrix(sub)
  out <- data.table(
    date = dates,
    variable = var,
    mean = colMeans(m),
    t(apply(m, 2, qs))
  )
  setnames(out, 4:8, c("q5", "q25", "median", "q75", "q95"))
  out[]
}
ts_summary <- rbindlist(list(
  summarise_vec("R", obs_dates),
  summarise_vec("infections", all_dates),
  summarise_vec("reports", obs_dates),
  summarise_vec("obs_reports", obs_dates),
  summarise_vec("imputed_reports", obs_dates[args$imputed_times]),
  summarise_vec("r", obs_dates[-1])
))
ts_summary <- merge(
  ts_summary, cases, by = "date", all.x = TRUE, sort = FALSE
)
fwrite(ts_summary, file.path(out, "timeseries.csv"))

scalar_vars <- c(
  grep("^params\\[", variables(draws), value = TRUE),
  "initial_infections[1]",
  grep("^delay_params\\[", variables(draws), value = TRUE),
  grep("^day_of_week_simplex\\[", variables(draws), value = TRUE),
  grep(paste0("^", state, "\\["), variables(draws), value = TRUE)
)
par_summary <- as.data.table(summarise_draws(
  subset_draws(draws, variable = scalar_vars),
  "mean", "sd",
  ~ quantile(.x, c(0.05, 0.25, 0.5, 0.75, 0.95)),
  "rhat", "ess_bulk", "ess_tail"
))
fwrite(par_summary, file.path(out, "parameters.csv"))

all_summary <- as.data.table(summarise_draws(
  draws, "rhat", "ess_bulk", "ess_tail"
))
fwrite(all_summary, file.path(out, "convergence_all.csv"))

# Timing and diagnostics ----------------------------------------------------
times <- fit$time()
diag <- fit$diagnostic_summary(quiet = TRUE)
sampler <- as.data.table(fit$sampler_diagnostics(format = "draws_df"))
max_td <- fit$metadata()$max_treedepth
n_draws <- posterior::ndraws(draws)
rt_ess <- all_summary[grepl("^R\\[", variable)]
min_ess_rt <- min(rt_ess$ess_bulk)
min_ess_all <- min(all_summary$ess_bulk, na.rm = TRUE)
chain_times <- as.data.table(times$chains)
fwrite(
  data.table(
    wall_time_s = wall,
    cmdstan_total_s = times$total,
    warmup_max_s = max(chain_times$warmup),
    sampling_max_s = max(chain_times$sampling),
    total_draws = n_draws,
    min_ess_bulk_R = min_ess_rt,
    min_ess_bulk_all = min_ess_all,
    ess_per_s_R_wall = min_ess_rt / wall,
    ess_per_s_R_sampling = min_ess_rt / max(chain_times$total),
    ess_per_s_all_wall = min_ess_all / wall,
    load = load
  ),
  file.path(out, "timing.csv")
)
fwrite(chain_times, file.path(out, "timing_chains.csv"))
fwrite(
  data.table(
    chain = seq_along(diag$num_divergent),
    divergences = diag$num_divergent,
    max_treedepth_hits = diag$num_max_treedepth,
    ebfmi = diag$ebfmi,
    max_treedepth = max_td,
    adapt_delta = fit$metadata()$adapt_delta,
    mean_stepsize = sampler[, mean(stepsize__), by = .chain]$V1,
    mean_n_leapfrog = sampler[, mean(n_leapfrog__), by = .chain]$V1,
    mean_treedepth = sampler[, mean(treedepth__), by = .chain]$V1
  ),
  file.path(out, "diagnostics.csv")
)

# Raw draws of key quantities for posterior comparison ----------------------
key <- subset_draws(
  draws,
  variable = c(
    "R", "params", "initial_infections", "delay_params",
    "day_of_week_simplex", state
  )
)
fwrite(as.data.table(key), file.path(out, "draws.csv.gz"))

# Versions ------------------------------------------------------------------
sink(file.path(out, "versions.txt"))
cat("EpiNow2 ", format(packageVersion("EpiNow2")), " @ ",
  packageDescription("EpiNow2")$RemoteSha, "\n",
  sep = ""
)
cat("cmdstanr ", format(packageVersion("cmdstanr")), "\n", sep = "")
cat("CmdStan ", cmdstanr::cmdstan_version(), "\n", sep = "")
cat("posterior ", format(packageVersion("posterior")), "\n", sep = "")
cat("primarycensored ", format(packageVersion("primarycensored")), "\n",
  sep = ""
)
cat("distspec ", format(packageVersion("distspec")), "\n", sep = "")
cat("Machine: ", system("sysctl -n machdep.cpu.brand_string", intern = TRUE),
  ", ", parallel::detectCores(), " cores\n",
  sep = ""
)
rt_label <- if (rt_model == "gp") "gp_opts()" else paste0("rw = ", rw_days)
cat("Rt model: ", rt_label, "\n", sep = "")
cat("Seed: ", seed, "\n\n", sep = "")
print(sessionInfo())
sink()
message("Done in ", round(wall, 1), " s")
