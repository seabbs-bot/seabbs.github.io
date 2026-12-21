# Map EpiNow2's Stan draws onto the Wren model's parameters, to check the
# two models against each other at the same values.
using CSV, DataFrames
using Statistics: mean

const EPINOW2_RESULTS = joinpath(@__DIR__, "epinow2", "results")

read_stan_draws(file = joinpath(EPINOW2_RESULTS, "draws.csv.gz")) =
    CSV.read(file, DataFrame)

stan_vector(row, name, n) = [row["$(name)[$(i)]"] for i in 1:n]
# Every element of a vector, however long.
stan_vector(row, name) = stan_vector(row, name,
    count(c -> startswith(c, "$name["), names(row)))

# The Rt submodel's parameters: the Gaussian process's magnitude, length
# scale and basis coefficients, or a random walk's step sd and steps (also
# scaled to standard normal draws), as the draws hold. Both have the mean
# of log Rt, and the random walks R1.
function stan_rt_values(row)
    log_R = log.(stan_vector(row, "R"))
    centred = (; log_R1 = log_R[1:1], log_R_mean = [mean(log_R)])
    hasproperty(row, "state_gp_eta[1]") && return VarNamedTuple(; centred...,
        α = row["params[4]"], ρ = row["params[5]"],
        η = reshape(stan_vector(row, "state_gp_eta"), 1, :))
    step_sd = row["params[4]"]
    steps = reshape(stan_vector(row, "state_rw_steps"), 1, :)
    # The steps as standard normal draws, as the ComposableTimeSeries walk
    # takes them.
    return VarNamedTuple(; centred..., step_sd, steps, ε = steps ./ step_sd)
end

function stan_values(row, data)
    θ = stan_vector(row, "delay_params", 8)
    return VarNamedTuple(;
        rt = stan_rt_values(row),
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
