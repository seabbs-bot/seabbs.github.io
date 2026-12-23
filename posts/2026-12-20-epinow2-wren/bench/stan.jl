# Map EpiNow2's Stan draws and starting values onto the Wren model's
# parameters, to check the two models at the same values and start both
# samplers from the same place.
using CSV, DataFrames, JSON

const EPINOW2_RESULTS = joinpath(@__DIR__, "epinow2", "results")

read_stan_draws(file = joinpath(EPINOW2_RESULTS, "draws.csv.gz")) =
    CSV.read(file, DataFrame)

stan_vector(row, name, n) = [row["$(name)[$(i)]"] for i in 1:n]
# Every element of a vector, however long.
stan_vector(row, name) = stan_vector(row, name,
    count(c -> startswith(c, "$name["), names(row)))

# The Rt submodel's parameters: the Gaussian process's magnitude, length
# scale and basis coefficients, or a random walk's step sd and steps (also
# as standard normal draws), as the draws hold. EpiNow2's first parameter is
# the exponential of the mean of log Rt.
function stan_rt_values(row)
    log_R_mean = [log(row["params[1]"])]
    hasproperty(row, "state_gp_eta[1]") && return VarNamedTuple(; log_R_mean,
        α = row["params[5]"], ρ = row["params[6]"],
        η = reshape(stan_vector(row, "state_gp_eta"), 1, :))
    step_sd = row["params[5]"]
    steps = reshape(stan_vector(row, "state_rw_steps"), 1, :)
    # The steps as standard normal draws, as the AR(1) walk takes them.
    return VarNamedTuple(; log_R_mean, step_sd, steps, ε = steps ./ step_sd)
end

function stan_values(row, data)
    θ = stan_vector(row, "delay_params", 8)
    return VarNamedTuple(;
        rt = stan_rt_values(row),
        gt = VarNamedTuple(; gt = VarNamedTuple(; a = θ[1], b = θ[2])),
        fraction_observed = row["params[2]"],
        relative_population = [row["params[4]"]] ./ data.population_mean,
        seed = VarNamedTuple(; log_I0 = [row["initial_infections[1]"]]),
        # Only the weights' shares matter to the reports. A total of 7 is the
        # prior mean.
        dow = VarNamedTuple(;
            weight = 7 .* stan_vector(row, "day_of_week_simplex", 7)),
        delay = VarNamedTuple(;
            inc = VarNamedTuple(; a = θ[3], b = θ[4]),
            rep = VarNamedTuple(; a = θ[5], b = θ[6]),
        ),
        trunc = VarNamedTuple(; trunc = VarNamedTuple(; a = θ[7], b = θ[8])),
        obs = VarNamedTuple(; dispersion = row["params[3]"]),
    )
end

# EpiNow2's own starting values, a set for each chain, which `fit.R` saves.
function stan_starts(file, data)
    return map(JSON.parsefile(file)) do start
        row = DataFrame(["$name[$i]" => value for (name, values) in start
            for (i, value) in enumerate(values)])
        return stan_values(only(eachrow(row)), data)
    end
end
