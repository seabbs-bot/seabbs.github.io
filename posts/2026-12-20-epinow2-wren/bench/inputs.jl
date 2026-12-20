# The data and priors of the EpiNow2 baseline, read from `data/spec.json`
# and `data/cases.csv`, which the R scripts in `epinow2/` write.
using CSV, DataFrames, Dates, JSON
using ComposableRecurrences

const DATA_DIR = joinpath(@__DIR__, "data")

# EpiNow2 weights each delay parameter's normal prior by `w`, which is a
# normal prior with its standard deviation divided by √w. Parameters with a
# lower bound of zero get the normal truncated there, Wren's HalfNormal(μ, σ).
function weighted_prior(p, weight)
    σ = p["sd"] / sqrt(weight)
    return p["lower"] === nothing ? Normal(p["mean"], σ) :
        HalfNormal(p["mean"], σ)
end

function delay_prior(d, family, names)
    w = get(d, "prior_weight", 1)
    a, b = (weighted_prior(d["params"][n], w) for n in names)
    return (; family, a, b)
end

# A fixed `n × days` indicator with a one at (index[t], t).
indicator(index, n) = Float64[index[t] == i for i in 1:n, t in eachindex(index)]

# A fixed steps × days indicator with a one on the first day of each segment
# after the first, where the random walk steps.
function knots(segments)
    starts = [t for t in 2:length(segments) if segments[t] != segments[t - 1]]
    return Float64[t == s for s in starts, t in eachindex(segments)]
end

function epinow2_data(; families = (; gamma = gamma_by_rate, lognormal),
        spec = JSON.parsefile(joinpath(DATA_DIR, "spec.json")),
        cases = CSV.read(joinpath(DATA_DIR, "cases.csv"), DataFrame))
    gt, rep = spec["generation_time"], spec["reporting_delay"]["components"]
    inc, rd, tr = rep["incubation_period"], rep["reporting_delay"],
        spec["truncation"]
    rt, obs = spec["rt"], spec["observation"]
    lognormal_names = ("meanlog", "sdlog")

    priors = (;
        rt = (;
            log_R1 = Normal(rt["initial"]["meanlog"], rt["initial"]["sdlog"]),
            step_sd = HalfNormal(0.0, rt["random_walk"]["step_sd_prior"]["sd"]),
        ),
        generation_time = delay_prior(gt, families.gamma, ("shape", "rate")),
        reporting = (;
            incubation = delay_prior(inc, families.lognormal, lognormal_names),
            reporting = delay_prior(rd, families.lognormal, lognormal_names),
        ),
        truncation = delay_prior(tr, families.lognormal, lognormal_names),
        log_I0_sd = Float64(spec["infections"]["initial_infections"]["sd"]),
        fraction_observed = HalfNormal(
            obs["ascertainment"]["mean"], obs["ascertainment"]["sd"]),
        dispersion = HalfNormal(0.0, obs["overdispersion"]["sd"]),
        pop_floor = Float64(spec["infections"]["population"]["pop_floor"]),
    )

    segments = Int.(rt["random_walk"]["segment_of_day"])
    weekdays = Int.(obs["day_of_week"]["day_of_week"])
    lags = (;
        generation = gt["pmf_length"],
        incubation = inc["pmf_length"],
        reporting = rd["pmf_length"],
        total = spec["reporting_delay"]["combined_max"] + 1,
        truncation = tr["pmf_length"],
    )
    return (;
        cases = reshape(Float64.(cases.confirm), 1, :),
        dates = Date.(cases.date),
        population = [Float64(spec["infections"]["population"]["pop"])],
        seeding_time = spec["time"]["seeding_time"],
        priors, lags,
        log_I0_mean = [spec["infections"]["initial_infections"]["mean_value"]],
        knot_to_day = knots(segments),
        dow_to_day = indicator(weekdays, 7),
    )
end
