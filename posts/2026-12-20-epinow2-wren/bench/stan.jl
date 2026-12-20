# Map EpiNow2's Stan draws onto the Wren model's parameters, to check the
# two models against each other at the same values.
using CSV, DataFrames
using Statistics: mean

const EPINOW2_RESULTS = joinpath(@__DIR__, "epinow2", "results")

read_stan_draws(file = joinpath(EPINOW2_RESULTS, "draws.csv.gz")) =
    CSV.read(file, DataFrame)

stan_vector(row, name, n) = [row["$(name)[$(i)]"] for i in 1:n]

# The random walk steps are the jumps in log Rt on the knot days, so they
# follow from Rt when the draws leave them out.
function stan_values(row, data)
    days, n_steps = size(data.cases, 2), size(data.knot_to_day, 1)
    log_R = log.(stan_vector(row, "R", days))
    knots = [findfirst(==(1.0), data.knot_to_day[k, :]) for k in 1:n_steps]
    steps = reshape(hasproperty(row, "state_rw_steps[1]") ?
        stan_vector(row, "state_rw_steps", n_steps) :
        log_R[knots] .- log_R[knots .- 1], 1, :)
    θ = stan_vector(row, "delay_params", 8)
    return VarNamedTuple(;
        rt = VarNamedTuple(; log_R1 = log_R[1:1], log_R_mean = [mean(log_R)],
            step_sd = row["params[4]"], steps),
        gt = VarNamedTuple(; gt = VarNamedTuple(; a = θ[1], b = θ[2])),
        fraction_observed = row["params[2]"],
        seed = VarNamedTuple(; log_I0 = [row["initial_infections[1]"]]),
        dow = VarNamedTuple(;
            weight = stan_vector(row, "day_of_week_simplex", 7)),
        delay = VarNamedTuple(;
            inc = VarNamedTuple(; a = θ[3], b = θ[4]),
            rep = VarNamedTuple(; a = θ[5], b = θ[6]),
        ),
        trunc = VarNamedTuple(; trunc = VarNamedTuple(; a = θ[7], b = θ[8])),
        obs = VarNamedTuple(; dispersion = row["params[3]"]),
    )
end
