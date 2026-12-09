using ComposableRecurrences
using ComposableRecurrences: Depletion, Primary, delay_masses,
    exponential_history, growth, pressure
using CensoredDistributions, Distributions

# Inputs: a generation interval and a reporting delay that both shorten on
# `change_day`, contacts that mostly stay within a stratum, each stratum's
# population, imported infections and the share of infections reported.
function model_inputs(strata, days; change_day = 50, max_delay = 14)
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
    ascertainment = [0.2 + 0.3 * (i - 1) / max(strata - 1, 1)
        for i in 1:strata, _ in 1:days]

    return (;
        generation_interval, generation_lags = 10, contacts, population,
        reporting_delay, imports, ascertainment,
        initial_infections = 20.0 * strata,
    )
end

# The model: a renewal with mixing between strata and depletion, then a
# reporting delay that changes over time.
function build_model(inputs)
    renewal = Recurrence(
        inputs.generation_interval; coupling = inputs.contacts,
        modifiers = (Depletion(PerStratum(inputs.population)),),
    )
    delay = Convolution(inputs.reporting_delay)
    return (; inputs..., renewal, delay)
end

# The log reproduction number of each stratum as an AR(1) process.
function ar1_log_R(params, ar = Recurrence([params.ar_coefficient]))
    return ar(; history = params.initial_log_R, add = params.innovations)
end

# Infections seeded on the growth path of the initial reproduction number.
function seed_infections(params, model)
    rate, profile = growth(model.renewal, exp.(params.initial_log_R))
    return exponential_history(
        model.initial_infections .* profile, rate, model.generation_lags
    )
end

# Run the model: the reproduction number, infections and expected reports.
function run_model(params, model; ar = Recurrence([params.ar_coefficient]),
        seed = seed_infections(params, model))
    log_R = ar1_log_R(params, ar)
    infections = model.renewal(
        exp.(log_R); history = seed, add = model.imports
    )
    expected = model.delay(infections; gain = model.ascertainment)
    return (; log_R, seed, infections, expected)
end

# Poisson log likelihood of the reports, up to a constant.
function loglik(params, model, reports; kwargs...)
    expected = run_model(params, model; kwargs...).expected
    return sum(reports .* log.(expected) .- expected)
end
