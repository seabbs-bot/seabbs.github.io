# The nowcasting model of example.jl written by hand: a preallocated loop for
# the log likelihood and a robot-written reverse pass for its gradient in the
# innovations and the AR coefficient. It takes plain arrays:
#
# - `generation_interval`: lags × days, weight on lag l = 1, 2, ... for day t
# - `contacts`: strata × strata
# - `population`: one per stratum
# - `reporting_delay`: (max_delay + 1) × days, weight on delay d = 0, 1, ...
#   for reference day t
# - `imports`: strata × days, added before depletion
# - `ascertainment`: strata × days, by report day
# - `seed`: strata × lags, infections on the days before day 1, oldest first
# - `initial_log_R`: one per stratum
using LinearAlgebra: mul!

# Work arrays for `strata` strata over `days` days.
function hand_workspace(strata, days, lags)
    return (;
        log_R = zeros(strata, days), R = zeros(strata, days),
        infections = zeros(strata, lags + days),
        susceptible = zeros(strata, days + 1),
        pressure = zeros(strata), mixed = zeros(strata, days),
        escape = zeros(strata, days), expected = zeros(strata, days),
        # Cotangents.
        log_R_bar = zeros(strata, days), infections_bar = zeros(strata,
            lags + days), susceptible_bar = zeros(strata),
        pressure_bar = zeros(strata), mixed_bar = zeros(strata),
        innovations_bar = zeros(strata, days),
    )
end

# The Poisson log likelihood, up to a constant, of `reports` (strata × days, by report day)
# given the innovations and AR coefficient.
function hand_loglik!(work, innovations, ar_coefficient, inputs, reports)
    (; generation_interval, contacts, population, reporting_delay,
        imports, ascertainment, seed, initial_log_R) = inputs
    strata, days = size(innovations)
    lags = size(seed, 2)
    kernel_lags = size(generation_interval, 1)
    max_delay = size(reporting_delay, 1) - 1
    (; log_R, R, infections, susceptible, pressure, mixed, escape) = work
    # AR(1) log R and R.
    @inbounds for t in 1:days, i in 1:strata
        previous = t == 1 ? initial_log_R[i] : log_R[i, t - 1]
        log_R[i, t] = ar_coefficient * previous + innovations[i, t]
        R[i, t] = exp(log_R[i, t])
    end
    # Renewal with mixing and depletion; column lags + t holds day t.
    infections[:, 1:lags] .= seed
    susceptible[:, 1] .= population
    @inbounds for t in 1:days
        fill!(pressure, 0)
        for l in 1:kernel_lags, j in 1:strata
            pressure[j] += generation_interval[l, t] * infections[j, lags + t - l]
        end
        mixed_t = view(mixed, :, t)
        mul!(mixed_t, contacts, pressure)
        for i in 1:strata
            v = R[i, t] * mixed_t[i] + imports[i, t]
            e = exp(-v / population[i])
            escape[i, t] = e
            infections[i, lags + t] = susceptible[i, t] * (1 - e)
            susceptible[i, t + 1] = susceptible[i, t] * e
        end
    end
    # Expected reports: infections of day t - d reported d days later.
    expected = work.expected
    fill!(expected, 0)
    @inbounds for t in 1:days, d in 0:min(max_delay, t - 1), i in 1:strata
        expected[i, t] += reporting_delay[d + 1, t - d] *
            infections[i, lags + t - d]
    end
    ll = zero(eltype(innovations))
    @inbounds for t in 1:days, i in 1:strata
        mu = ascertainment[i, t] * expected[i, t]
        n = reports[i, t]
        ll += n * log(mu) - mu
    end
    return ll
end

# The gradient of `hand_loglik!` in the innovations and the AR coefficient,
# from the values `hand_loglik!` left in `work`.
function hand_gradient!(work, innovations, ar_coefficient, inputs, reports)
    ll = hand_loglik!(work, innovations, ar_coefficient, inputs, reports)
    (; generation_interval, contacts, population, reporting_delay,
        ascertainment, seed, initial_log_R) = inputs
    strata, days = size(innovations)
    lags = size(seed, 2)
    kernel_lags = size(generation_interval, 1)
    max_delay = size(reporting_delay, 1) - 1
    (; log_R, R, infections, susceptible, mixed, escape, log_R_bar,
        infections_bar, susceptible_bar, pressure_bar, mixed_bar,
        innovations_bar) = work
    # Likelihood, then the reporting delay.
    fill!(infections_bar, 0)
    @inbounds for t in 1:days, i in 1:strata
        rho = ascertainment[i, t]
        mu_bar = (reports[i, t] / (rho * work.expected[i, t]) - 1) * rho
        for d in 0:min(max_delay, t - 1)
            infections_bar[i, lags + t - d] += reporting_delay[d + 1, t - d] *
                mu_bar
        end
    end
    # Renewal, backwards in time.
    fill!(susceptible_bar, 0)
    @inbounds for t in days:-1:1
        for i in 1:strata
            e, s = escape[i, t], susceptible[i, t]
            i_bar = infections_bar[i, lags + t]
            s_next_bar = susceptible_bar[i]
            susceptible_bar[i] = i_bar * (1 - e) + s_next_bar * e
            v_bar = s * (s_next_bar - i_bar) * e * (-1 / population[i])
            log_R_bar[i, t] = v_bar * mixed[i, t] * R[i, t]
            mixed_bar[i] = v_bar * R[i, t]
        end
        mul!(pressure_bar, transpose(contacts), mixed_bar)
        for l in 1:kernel_lags, j in 1:strata
            infections_bar[j, lags + t - l] += generation_interval[l, t] *
                pressure_bar[j]
        end
    end
    # AR(1), backwards in time.
    ar_bar = zero(ll)
    @inbounds for i in 1:strata
        carry = zero(ll)
        for t in days:-1:1
            carry += log_R_bar[i, t]
            innovations_bar[i, t] = carry
            previous = t == 1 ? initial_log_R[i] : log_R[i, t - 1]
            ar_bar += carry * previous
            carry *= ar_coefficient
        end
    end
    return ll, innovations_bar, ar_bar
end

# The plain arrays of a package model from model.jl, for `days` days. A
# change-point kernel is expanded to one column a day; this reads the
# package's internal piecewise fields, which have no public accessor.
function kernel_columns(kernel::TimeVarying, days)
    piecewise = kernel.x
    segment(t) = searchsortedlast(piecewise.starts, t)
    return reduce(hcat, (piecewise.x[:, segment(t)] for t in 1:days))
end
kernel_columns(kernel::AbstractVector, days) = repeat(kernel, 1, days)

function hand_inputs(params, model, days; seed = seed_infections(params, model))
    return (;
        generation_interval = kernel_columns(model.generation_interval, days),
        reporting_delay = kernel_columns(model.reporting_delay, days),
        model.contacts, model.population, model.imports,
        model.ascertainment, seed,
        initial_log_R = vec(params.initial_log_R),
    )
end
