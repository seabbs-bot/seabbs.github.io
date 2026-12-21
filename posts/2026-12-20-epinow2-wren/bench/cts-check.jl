# Check the ComposableTimeSeries Rt submodels inside the EpiNow2 model: at
# EpiNow2's posterior draws (with φ = 0 the AR(1) walk is the random walk)
# against EpiNow2's Rt and infections, Enzyme against ForwardDiff and
# Reactant against Enzyme. Writes `results-gp/cts-check.csv`.
#
#   julia --project=<env with ComposableTimeSeries> cts-check.jl
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
include(joinpath(@__DIR__, "gp.jl"))
include(joinpath(@__DIR__, "gp-model.jl"))
include(joinpath(@__DIR__, "cts.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))
draws = CSV.read(joinpath(DATA_DIR, "check_draws.csv"), DataFrame)
rt_prior(d) = merge(d.priors.rt, (; φ = Uniform(-1.0, 1.0)))
cts_model(d, rt) = epinow2_rt(rt(rt_prior(d), d.knot_to_day, 1), d)

# EpiNow2's walk as standard normal draws scaled by the step sd.
function cts_values(row, data, rt)
    v = stan_values(row, data)
    (; steps, step_sd, log_R_mean) = v.data.rt.data
    ε = steps ./ step_sd
    rt_values = rt === cts_ar_walk_log_R ?
        VarNamedTuple(; step_sd, φ = [0.0], ε, log_R_mean) :
        VarNamedTuple(; step_sd, ε, log_R_mean)
    return VarNamedTuple(merge(v.data, (; rt = rt_values)))
end

data = epinow2_data()
closed_form = epinow2_data(; families = (;
    gamma = censored_gamma_by_rate, lognormal = censored_lognormal))
Reactant.set_default_backend("cpu")
checks = DataFrame()
for rt in (cts_random_walk_log_R, cts_ar_walk_log_R)
    model = cts_model(data, rt)
    enzyme = VecModel(model, DEFAULT_AD)
    forward = VecModel(model, AutoForwardDiff())
    reactant = VecModel(cts_model(closed_form, rt), AutoReactant(DEFAULT_AD))
    for row in eachrow(draws)
        values = cts_values(row, data, rt)
        tq = tracked_quantities(simulate(model, FromValues(values)))
        x = vector_parameters(enzyme, FromValues(values))
        lp, grad = lp_and_grad(enzyme, x)
        lp_fd, grad_fd = lp_and_grad(forward, x)
        lp_rx, grad_rx = lp_and_grad(reactant, x)
        push!(checks, (; rt = string(rt), draw = row.draw,
            Rt = relerr(vec(tq[:Rt]), stan_vector(row, "R", 120)),
            infections = relerr(vec(tq[:latent_infections]),
                stan_vector(row, "infections", 134)),
            lp_enzyme_vs_forwarddiff = abs(lp - lp_fd),
            grad_enzyme_vs_forwarddiff = relerr(grad, grad_fd),
            lp_reactant_vs_enzyme = abs(lp_rx - lp),
            grad_reactant_vs_enzyme = relerr(grad_rx, grad)))
    end
end
CSV.write(joinpath(@__DIR__, "results-gp", "cts-check.csv"), checks)
show(checks; allcols = true)
println()
