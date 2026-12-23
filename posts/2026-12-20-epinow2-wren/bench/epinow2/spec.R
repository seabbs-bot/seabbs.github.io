# Write ../data/spec.json, the model contract for the Wren recreation.
# Run from this folder with `Rscript spec.R` after `Rscript fit.R`.
# Every number is read from the Stan data EpiNow2 built for the default fit,
# with its Gaussian process on Rt. The random walks that can replace it are
# set up as EpiNow2 sets them up, and checked against the Stan data of the
# random walk fits where those exist.
.libPaths(c(file.path(getwd(), "library"), .libPaths()))
source("settings.R")
d <- readRDS(file.path("fit", "results", "stan_data.rds"))
cases <- data.table::fread("../data/cases.csv")

group <- function(x, groups, i) x[groups[i]:(groups[i + 1] - 1)]
dist_names <- c("lognormal", "gamma", "weibull", "exponential")
delay_names <- c(
  "generation_time", "incubation_period", "reporting_delay", "truncation"
)
param_names <- list(
  gamma = c("shape", "rate"), lognormal = c("meanlog", "sdlog")
)
delays <- lapply(seq_len(d$delay_n), function(i) {
  family <- dist_names[d$delay_dist[i]]
  nm <- param_names[[family]]
  mean <- group(d$delay_params_mean, d$delay_params_groups, i)
  sd <- group(d$delay_params_sd, d$delay_params_groups, i)
  lower <- group(d$delay_params_lower, d$delay_params_groups, i)
  list(
    family = family,
    max = d$delay_max[i],
    pmf_length = d$delay_max[i] + 1,
    params = setNames(lapply(seq_along(nm), function(j) {
      list(
        prior = "Normal", mean = mean[j], sd = sd[j],
        lower = if (is.finite(lower[j])) lower[j] else NULL
      )
    }), nm),
    prior_weight = d$delay_weight[i]
  )
})
names(delays) <- delay_names

# Reference PMFs at the prior means, for checking discretisation
ref_pmf <- function(i) {
  dl <- delays[[i]]
  m <- vapply(dl$params, function(p) p$mean, numeric(1))
  pdist <- switch(dl$family, gamma = pgamma, lognormal = plnorm)
  args <- c(
    list(
      x = 0:dl$max, pdist = pdist, pwindow = 1, swindow = 1, D = dl$max + 1
    ),
    as.list(m)
  )
  do.call(primarycensored::dprimarycensored, args)
}
ref <- setNames(lapply(seq_along(delays), ref_pmf), delay_names)
gt <- ref$generation_time
gt_lt <- c(0, gt[-1] / sum(gt[-1]))
report_pmf <- convolve(
  ref$incubation_period, rev(ref$reporting_delay), type = "open"
)

prior <- function(k) {
  dist <- c("LogNormal", "Gamma", "Normal")[d$prior_dist[k] + 1]
  p <- d$prior_dist_params[(2 * k - 1):(2 * k)]
  pn <- switch(dist,
    LogNormal = c("meanlog", "sdlog"), Gamma = c("shape", "rate"),
    Normal = c("mean", "sd")
  )
  c(list(dist = dist), setNames(as.list(p), pn),
    list(lower = d$params_lower[k], upper = d$params_upper[k]))
}
# The prior of the parameter with Stan id `id` (as `param_id_alpha`).
prior_of <- function(id) prior(d$params_variable_lookup[id])

# A random walk with a step every `days` days: EpiNow2 places a step on each
# multiple of `days` (`rt_state_spec()`), here as the observed days the steps
# land on. A walk fitted by `fit.R` must agree.
random_walk_knots <- function(days) {
  knots <- seq_len(d$it %/% days) * days
  fitted <- file.path("fit", paste0("results-rw", days), "stan_data.rds")
  if (file.exists(fitted)) {
    rw <- readRDS(fitted)
    stopifnot(rw$n_rw_knots == length(knots))
    stopifnot(all(rw$state_seg == findInterval(
      seq_len(d$it), sort(unique(c(1L, knots)))
    )))
  }
  knots
}
step_sd <- distspec::get_parameters(EpiNow2:::rw_component(1L)$sd)
# The mean and sd that log normal priors are given by, before EpiNow2 turns
# them into meanlog and sdlog: the Rt prior of `fit.R` and the length scale
# prior of `gp_opts()`.
length_scale <- as.list(formals(EpiNow2::gp_opts)$ls)

spec <- list(
  source = paste(
    "EpiNow2 estimate_infections() @ 13fdbce63f4a231018dadd6651ec161b5b16d642",
    "(GitHub main), cmdstanr backend. Values read from the Stan data list."
  ),
  data = list(
    file = "cases.csv",
    first_date = as.character(min(cases$date)),
    last_date = as.character(max(cases$date)),
    n_obs = d$it,
    source = "EpiNow2::example_confirmed (Italy), last 120 days"
  ),
  time = list(
    seeding_time = d$seeding_time,
    t_total = d$t,
    horizon = d$horizon,
    note = paste(
      "Infections run over t_total = seeding_time + n_obs days, starting",
      "seeding_time days before the first observation. Rt, reports and the",
      "likelihood cover the n_obs observed days. seeding_time =",
      "round(max(sum of mean delays, generation time max))."
    )
  ),
  generation_time = c(delays$generation_time, list(
    left_truncate_day_0 = TRUE,
    note = paste(
      "Discretised PMF over 0..max, then p(0) set to 0 and the rest",
      "renormalised. Infectiousness lambda_t = sum_{s=1}^{max} g_s I_{t-s}.",
      "Priors on shape and rate are weighted by prior_weight (target +=",
      "w * normal_lpdf), lower bound 0, no truncation correction."
    )
  )),
  reporting_delay = list(
    components = list(
      incubation_period = delays$incubation_period,
      reporting_delay = delays$reporting_delay
    ),
    combined_max = d$delay_max[2] + d$delay_max[3],
    note = paste(
      "Each component discretised separately, then the PMFs are convolved",
      "(length 25). Expected reports at observed day t are",
      "sum_{s=0}^{24} p_s I_{t-s}. Component priors weighted by",
      "prior_weight."
    )
  ),
  truncation = c(delays$truncation, list(
    note = paste(
      "Right truncation. With F the discretised CDF (cumulative sum of the",
      "PMF over 0..max), the expected report at observed day n_obs - k",
      "(k = 0..max) is multiplied by F(k). Applied after the day of week",
      "and ascertainment scaling. Prior weight 1 (trunc_opts default",
      "weight_prior = FALSE)."
    )
  )),
  discretisation = list(
    method = "primarycensored, double interval censored",
    primary = "uniform, window 1",
    secondary_window = 1,
    formula = paste(
      "p(d) = (Fpc(d + 1) - Fpc(d)) / Fpc(max + 1) for d = 0..max, where",
      "Fpc is the primary-censored CDF with a Uniform(0, 1) primary event",
      "(Stan: primarycensored_sone_pmf_vectorized(max, L = 0, D = max + 1))."
    ),
    reference_pmfs_at_prior_means = list(
      generation_time = ref$generation_time,
      generation_time_left_truncated = gt_lt,
      incubation_period = ref$incubation_period,
      reporting_delay = ref$reporting_delay,
      reporting_combined = report_pmf,
      truncation = ref$truncation,
      truncation_cdf = cumsum(ref$truncation)
    )
  ),
  rt = list(
    initial = c(prior(1), list(
      applies_to = "R_1, the first observed day",
      by_moments = rt_prior
    )),
    gaussian_process = list(
      kernel = "Matern 3/2", nu = d$gp_nu, M = d$gp_M,
      boundary_scale = d$gp_boundary_scale, n_free = d$gp_n_free,
      diff = d$gp_diff,
      alpha_prior = prior_of(d$param_id_alpha),
      rho_prior = c(prior_of(d$param_id_rho), list(
        by_moments = list(mean = length_scale$mean, sd = length_scale$sd)
      )),
      eta_prior = "Normal(0, 1)",
      note = paste(
        "Hilbert space approximate GP (gp_opts() defaults) on the daily",
        "changes in log R: with diff = 1 the GP has n_free - 1 points,",
        "1, ..., n_free - 1, on the domain centre +/- L with L =",
        "boundary_scale times their half-range, and log R_t is the sum",
        "of the changes up to day t. EpiNow2 centres log R over the",
        "observed days and applies the prior to R_1 with a Jacobian",
        "adjustment. rho_prior is truncated at its upper bound."
      )
    ),
    random_walk = list(
      step_sd_prior = list(
        dist = "Normal", mean = step_sd$mean, sd = step_sd$sd, lower = 0
      ),
      steps_prior = "Normal(0, step_sd)",
      knots = list(daily = random_walk_knots(1), weekly = random_walk_knots(7)),
      note = paste(
        "Alternatives to the GP: rt_opts(rw = 1) and rt_opts(rw = 7) with",
        "gp = NULL. log R_t = log R_1 + the sum of the steps on knot days",
        "up to t. The daily walk has a step on day 1 too, which the",
        "centring cancels but its prior keeps. As for the GP, EpiNow2",
        "centres log R and applies the prior to R_1, which is the same",
        "model as R_1 ~ prior with uncentred steps."
      )
    )
  ),
  infections = list(
    initial_infections = list(
      dist = "Normal",
      mean = "log(mean(first 7 observed cases))",
      mean_value = log(mean(head(cases$confirm, 7))),
      sd = 2,
      note = paste(
        "On the reported scale. seed[1] = exp(initial_infections - r *",
        "seeding_time) / fraction_observed and seed[s] = seed[s-1] * exp(r)",
        "for s = 2..seeding_time, where r solves",
        "R_1 * sum_k g_k exp(-r k) = 1 with g the left-truncated generation",
        "time PMF (Newton, abs tol 1e-3, start at the largest lower bound",
        "log(R)/mean_gt or (log R + log g_k)/k)."
      )
    ),
    renewal = paste(
      "For each observed day t (u = seeding_time + t): lambda_t =",
      "sum_{s=1}^{max} g_s I_{u-s}; S_t = max(pop_floor, pop - C_t) where",
      "C_t is the cumulative infections up to u - 1 including the seeds;",
      "I_u = S_t * max(0, -expm1(-R_t lambda_t / S_t))."
    ),
    population = c(prior_of(d$param_id_pop), list(
      pop_floor = d$pop_floor, use_pop = d$use_pop,
      pop_period = "all (depletion over the whole series)",
      note = paste(
        "Bounded at zero, with no truncation correction and no weight on",
        "the prior."
      )
    ))
  ),
  observation = list(
    order = c(
      "convolve infections with the reporting PMF",
      "multiply by 7 * day_of_week_simplex[day_of_week]",
      "multiply by fraction_observed",
      "apply right truncation"
    ),
    day_of_week = list(
      week_length = d$week_effect,
      prior = "simplex[7] with no explicit prior (uniform, Dirichlet(1))",
      coding = "lubridate::wday(week_start = 1): Monday = 1, Sunday = 7",
      day_of_week = d$day_of_week
    ),
    ascertainment = c(prior(2), list(
      name = "fraction_observed", upper = "none"
    )),
    family = "negative binomial (neg_binomial_2)",
    overdispersion = c(prior(3), list(
      name = "reporting_overdispersion",
      phi = "1 / reporting_overdispersion^2"
    )),
    likelihood_days = "all 120 observed days"
  ),
  stan_parameter_names = list(
    "params[1]" = "R level (centred, natural scale); not R_1",
    "params[2]" = "fraction_observed",
    "params[3]" = "reporting_overdispersion",
    "params[4]" = "pop, the population",
    "params[5]" = "GP magnitude alpha (random walk step sd in rw fits)",
    "params[6]" = "GP length scale rho",
    "initial_infections[1]" = "log initial infections (reported scale)",
    "delay_params[1:2]" = "generation time gamma shape, rate",
    "delay_params[3:4]" = "incubation lognormal meanlog, sdlog",
    "delay_params[5:6]" = "reporting lognormal meanlog, sdlog",
    "delay_params[7:8]" = "truncation lognormal meanlog, sdlog",
    "day_of_week_simplex[1:7]" = "Monday to Sunday",
    "state_gp_eta[1:M]" = "GP basis coefficients",
    "state_rw_steps" = "random walk steps (rw fits)",
    "R[1:120]" = "Rt on each observed day"
  )
)
jsonlite::write_json(
  spec, "../data/spec.json",
  auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"
)
