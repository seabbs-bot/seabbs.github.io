# Prior predictive simulation from the same model code that is fitted.
#
#   julia --project=. prior-predictive.jl
#
# Writes `results-wren/prior-predictive.csv`, quantiles by day of Rt,
# infections, expected and simulated reported cases, and
# `results-wren/prior-predictive-draws.csv`, 20 of the trajectories.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
using DataFrames, CSV, Random, Dates
using Statistics: quantile

data = epinow2_data()

# The fitted model is conditioned on the cases. Without that, simulating it
# draws every parameter from its prior, and then the cases themselves.
# `@track` exposes the series computed inside the model.
prior_model = decondition(epinow2(data), @vn(obs.cases))
draws = [simulate(prior_model, Xoshiro(i)) for i in 1:200]

# Each draw's series as a strata × days matrix.
series(draw, name) = name == :cases ? parameters(draw)[@vn(obs.cases)] :
    tracked_quantities(draw)[name]

seed_dates = data.dates[1] .- Day.(data.seeding_time:-1:1)
variables = [
    ("R", :Rt, data.dates),
    ("infections", :latent_infections, vcat(seed_dates, data.dates)),
    ("reports", :expected_reports, data.dates),
    ("obs_reports", :expected_observed, data.dates),
    ("cases", :cases, data.dates),
]
values(name) = stack(vec(series(d, name)) for d in draws)  # days × draws

summary = DataFrame([begin
    q = quantile(x[t, :], [0.05, 0.25, 0.5, 0.75, 0.95])
    (; date = dates[t], variable, q5 = q[1], q25 = q[2], median = q[3],
        q75 = q[4], q95 = q[5])
end for (variable, name, dates) in variables
    for x in (values(name),) for t in eachindex(dates)])

trajectories = DataFrame([(; draw = i, date = dates[t], variable,
    value = x[t, i])
    for (variable, name, dates) in variables
    for x in (values(name),) for i in 1:20 for t in eachindex(dates)])

out = joinpath(@__DIR__, "results-wren")
mkpath(out)
CSV.write(joinpath(out, "prior-predictive.csv"), summary)
CSV.write(joinpath(out, "prior-predictive-draws.csv"), trajectories)
show(filter(r -> r.date == data.dates[end], summary); allcols = true)
println()
