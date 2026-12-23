# EpiNow2 baseline

Fits `EpiNow2::estimate_infections()` from GitHub main at
`13fdbce63f4a231018dadd6651ec161b5b16d642` with the cmdstanr backend.
Run these commands from this folder with R 4.6.0 and CmdStan 2.40.0.
`install.R` puts EpiNow2 in `./library`; its dependencies come from the user
library at the versions listed in `results/versions.txt`.

```sh
Rscript install.R
Rscript fit.R
Rscript check_draws.R
EPINOW2_RT=rw EPINOW2_RW=1 Rscript fit.R
EPINOW2_RT=rw EPINOW2_RW=1 Rscript check_draws.R
EPINOW2_RT=rw EPINOW2_RW=7 Rscript fit.R
EPINOW2_RT=rw EPINOW2_RW=7 Rscript check_draws.R
Rscript spec.R
```

`EPINOW2_RT` picks the Rt model (`settings.R`): `gp`, EpiNow2's default Gaussian process, or `rw`, a random walk with a step every `EPINOW2_RW` days.
The Gaussian process fit writes `results/` and `../data/`.
The random walk fits write everything, their inputs too, to `results-rw1/` and `results-rw7/`.
The daily random walk runs 1000 warmup and 8000 kept draws in all.
`EPINOW2_SEED` sets the seed, and `EPINOW2_OUT` another results folder for it.

The default `fit.R` writes `../data/cases.csv` (the last 120 days of
`example_confirmed`), `../data/stan_data.json` (the exact data list passed to
Stan), the fit object in `fit/results/` (not tracked) and these files in
`results/`.

- `timeseries.csv`: mean, median, 50% and 90% intervals by date for `R`,
  `infections`, `reports` (expected, before truncation), `obs_reports`
  (expected, after truncation), `imputed_reports` (posterior predictive) and
  `r` (growth rate).
- `parameters.csv`: summaries, Rhat and ESS for all scalar parameters.
- `convergence_all.csv`: Rhat and ESS for every variable.
- `timing.csv`, `timing_chains.csv`: wall time of the `estimate_infections()`
  call (compilation excluded, Stan data preparation included), CmdStan
  warmup and sampling time per chain, and minimum bulk ESS per second.
- `diagnostics.csv`: divergences, tree depth hits, E-BFMI, step size,
  leapfrog steps and tree depth per chain.
- `draws.csv.gz`: draws of `R`, `params`, `initial_infections`,
  `delay_params`, `day_of_week_simplex` and the latent state of the Rt model
  (`state_gp_eta` or `state_rw_steps`).
- `versions.txt`: package versions, machine and `sessionInfo()`.

`spec.R` writes `../data/spec.json`, the model contract for the Wren version.
It reads every prior and setting from the Stan data of the default fit and
adds reference delay PMFs at the prior means computed with `primarycensored`.
It also sets up the daily and weekly random walks as EpiNow2 does, and checks
them against the Stan data of the random walk fits.

`check_draws.R` writes `check_draws.csv`, to `../data/` for the default fit
and to the results folder of the others: five posterior draws
(1, 500, 1000, 1500, 2000) of every parameter, with `R`, `infections`,
`reports` and `obs_reports` recomputed at full precision from those exact
parameter values. CmdStan saves draws to 6 significant figures, so the script
compiles a copy of the pinned model that also outputs the parameters and
transformed parameters as generated quantities and runs standalone generated
quantities. The day of week simplex is renormalised after rounding. `fit.R`
also writes `../data/stan_inits.json`, the inits of each chain.

## Settings

- Generation time `gt_opts(example_generation_time)`, delays
  `delay_opts(example_incubation_period + example_reporting_delay)`.
- Truncation `trunc_opts(LogNormal(meanlog = Normal(0.9, 0.1),
  sdlog = Normal(0.6, 0.1), max = 10))`, in the style of the
  `estimate_truncation()` output in the EpiNow2 prior choice guide.
- `rt_opts(prior = LogNormal(mean = 2, sd = 0.1), pop = Normal(mean = 60e6, sd = 6e6),
  pop_period = "all")` and `gp = gp_opts()`, EpiNow2's default Gaussian
  process. The random walk fits set `rw = 1` or `rw = 7` and `gp = NULL`.
  `pop_period = "all"` makes depletion act over the fitted period; the
  default (`"forecast"`) only applies it to forecasts.
- `obs_opts(scale = Normal(mean = 0.4, sd = 0.05))`, otherwise defaults
  (negative binomial, day of week effect).
- `forecast = NULL` (no forecast horizon).
- `stan_opts()` defaults (NUTS, 2000 samples over 4 chains, 500 warmup per
  chain, `adapt_delta = 0.9`, `max_treedepth = 12`) with 4 parallel chains
  and seed 20261220. The daily random walk takes 8000 samples and 1000
  warmup per chain.

`fit.R` patches one bug in `create_stan_delays()` on this commit. It looks up
`weight_prior` with `delays[parametric]`, which indexes the option objects
with a mask over the flattened delays. With a composite delay and truncation
this errors. The patch indexes `rep(delays, type_n)[parametric]` instead.
