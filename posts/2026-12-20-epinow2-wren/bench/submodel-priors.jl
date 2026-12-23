# Prior draws from each submodel on its own, with the inputs of the fit.
#
#   julia --project=. submodel-priors.jl
#
# Writes `results-wren/submodel-priors-NAME.csv` for each submodel, with a
# row per draw and position. `plot.jl` draws them. Each submodel is a model
# in its own right, so `simulate` draws from it and `return_value` gives
# what it hands to its parent.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
using DataFrames, CSV, Random, Dates
using Statistics: mean

const DRAWS = 200
data = epinow2_data()
(; priors, lags, dates) = data
strata, days = 1, length(dates)
seed_dates = dates[1] .- Day.(data.seeding_time:-1:1)

# `DRAWS` draws of a submodel's return value, each from its own seed.
draw(model; offset = 0) = [return_value(simulate(model, Xoshiro(offset + i)))
    for i in 1:DRAWS]

# A long table with a row per draw and position.
long(values, positions; name = :x) = DataFrame([(; draw = i,
    name => positions[t], value = values[i][t])
    for i in eachindex(values) for t in eachindex(positions)])

out = joinpath(@__DIR__, "results-wren")
save(name, table) = CSV.write(
    joinpath(out, "submodel-priors-$name.csv"), table)

# Delays: the generation interval (lags from 1), incubation plus reporting
# and the right truncation delay (lags from 0).
generation = draw(generation_interval(priors.generation_time,
    lags.generation))
reporting = draw(reporting_delay(priors.reporting, lags))
truncation_pmf = draw(delay_pmf(priors.truncation, lags.truncation))
save("delays", vcat(
    insertcols!(long(generation, 1:(lags.generation - 1); name = :lag),
        1, :delay => "Generation interval"),
    insertcols!(long(reporting, 0:(lags.total - 1); name = :lag),
        1, :delay => "Incubation and reporting"),
    insertcols!(long(truncation_pmf, 0:(lags.truncation - 1); name = :lag),
        1, :delay => "Right truncation")))

# EpiNow2's default Gaussian process on log Rt, as Rt, and the weekly
# random walk that can replace it.
as_R(log_R) = [exp.(vec(x)) for x in log_R]
R = as_R(draw(gp_log_R(priors.rt, data.gp_basis.ϕ, data.gp_basis.hsgp,
    strata)))
save("gaussian-process", long(R, dates; name = :date))
walk = as_R(draw(random_walk_log_R(priors.rt, data.knots.weekly,
    strata)))
save("random-walk", long(walk, dates; name = :date))

# Seed infections, with the generation interval at its prior mean, Rt at
# the median of its initial prior and the prior mean ascertainment.
g = mean(generation)
R1 = [exp(priors.rt.log_R1.μ)]
seed = draw(seed_infections(data.log_I0_mean, priors.log_I0_sd, g, R1,
    priors.fraction_observed.μ, data.seeding_time))
save("seed-infections", long(vec.(seed), seed_dates; name = :date))

# The renewal is not a random submodel: given Rt, the generation interval,
# the seed and the population, it is fixed. Here each
# draw pairs the draws above with a draw of the population, so the
# infections are a draw from the prior over the observed days.
populations = [data.population_mean .* rand(Xoshiro(i), priors.population)
    for i in 1:DRAWS]
infections = [vec(renewal(generation[i], seed[i], populations[i],
        priors.pop_floor)(reshape(R[i], 1, :); history = seed[i]))
    for i in 1:DRAWS]
save("renewal", long(infections, dates; name = :date))

# Day of the week: the multipliers for the first week, by weekday.
week = 1:7
multipliers = [vec(x)[week] for x in draw(day_of_week(data.weekday))]
save("day-of-week", long(multipliers, Dates.dayabbr.(dates[week]);
    name = :weekday))

# Right truncation: the share of each day's reports made by the last day,
# by days before the last day.
share = draw(truncation(priors.truncation, lags.truncation, days))
recent = 0:20
save("truncation", long([vec(x)[end .- recent] for x in share], recent;
    name = :days_before_end))

# Observations: negative binomial counts around a fixed expected curve, the
# EpiNow2 posterior median of the expected reports after truncation.
fitted = CSV.read(joinpath(@__DIR__, "epinow2", "results", "timeseries.csv"),
    DataFrame)
expected = sort(filter(r -> r.variable == "obs_reports", fitted), :date)
μ = reshape(expected.median, 1, :)
cases = draw(negative_binomial(μ, priors.dispersion))
observation = long(vec.(cases), Date.(expected.date); name = :date)
observation.expected = repeat(expected.median; outer = DRAWS)
save("observation", observation)
println("Wrote ", DRAWS, " draws from each submodel to ", out)
