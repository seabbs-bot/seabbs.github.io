using ComposableRecurrences
using ComposableRecurrences: Depletion, Primary, contributions, delay_masses,
    exponential_history, growth, pressure
using CensoredDistributions, Distributions

# Inputs: a generation interval and a reporting delay that both shorten on
# `change_day`, contacts that mostly stay within a stratum, each stratum's
# population, imported infections and the share of infections reported.
function nowcast_inputs(strata, days; change_day = 50, max_delay = 14)
    # A generation interval starts at lag 1, so drop the lag 0 mass.
    generation_interval = TimeVarying([
        1 => delay_masses(Gamma(4, 1.25), 11)[2:end],
        change_day => delay_masses(Gamma(4, 0.75), 11)[2:end],
    ])
    contacts = [0.9 * (i == j) + 0.1 / strata for i in 1:strata, j in 1:strata]
    population = fill(2.0e4, strata)
    reporting_delay = TimeVarying([
        1 => delay_masses(LogNormal(1.5, 0.5), max_delay + 1),
        change_day => delay_masses(LogNormal(1.0, 0.5), max_delay + 1),
    ], Primary())
    imports = [t % 7 == 0 ? 2.0 : 0.0 for _ in 1:strata, t in 1:days]
    ascertainment = repeat(range(0.2, 0.5; length = strata), 1, days + max_delay)

    return (;
        generation_interval, generation_lags = 10, contacts, population,
        reporting_delay, max_delay, imports, ascertainment,
        initial_infections = 20.0 * strata,
    )
end

# The model: a renewal with mixing between strata and depletion, then a
# reporting delay that changes over time.
function nowcast_model(inputs)
    renewal = Recurrence(
        inputs.generation_interval; coupling = inputs.contacts,
        modifiers = (Depletion(PerStratum(inputs.population)),),
    )
    delay = Convolution(inputs.reporting_delay)
    return (; inputs..., renewal, delay)
end

# The log reproduction number of each stratum as an AR(1) process.
function ar1_log_R(params)
    ar = Recurrence([params.ar_coefficient])
    return ar(; history = params.initial_log_R, add = params.innovations)
end

# Infections seeded on the growth path of the initial reproduction number.
function seed_infections(params, model)
    rate, profile = growth(model.renewal, exp.(params.initial_log_R))
    return exponential_history(
        model.initial_infections .* profile, rate, model.generation_lags
    )
end

# Run the model: the reproduction number, infections and the expected
# reports by stratum, delay and reference day, up to day `stop`.
function run_model(params, model; stop)
    log_R = ar1_log_R(params)
    seed = seed_infections(params, model)
    infections = model.renewal(
        exp.(log_R); history = seed, add = model.imports
    )
    expected = contributions(
        model.delay, infections;
        gain = model.ascertainment, indexing = Primary(), stop,
    )
    return (; log_R, seed, infections, expected)
end

# Which cells of the reporting triangle have been reported by `days`.
reported_by(days, strata, max_delay) =
    [t + d <= days for _ in 1:strata, d in 0:max_delay, t in 1:days]

# Poisson log likelihood of the reports seen by the last day.
function loglik(params, model, reports)
    days = size(reports, 3)
    run = run_model(params, model; stop = days)
    seen = reported_by(days, size(reports, 1), model.max_delay)
    return sum(logpdf.(Poisson.(run.expected), reports) .* seen)
end
