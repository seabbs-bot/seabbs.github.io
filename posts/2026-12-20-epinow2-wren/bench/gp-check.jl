# Check the Wren model with EpiNow2's Gaussian process on Rt against EpiNow2
# at the same parameter values, its Enzyme gradient against ForwardDiff and
# its Reactant gradient against Enzyme.
#
#   julia --project=. gp-check.jl
#
# Reads `epinow2/results-gp/check_draws.csv` (from `epinow2/check_draws-gp.R`)
# and writes `results-gp/check.csv` and `results-gp/check-reactant.csv`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "gp.jl"))
include(joinpath(@__DIR__, "gp-model.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))

# EpiNow2's Gaussian process parameters in place of the random walk's.
function stan_values_gp(row, data)
    v = stan_values(row, data)
    rt = VarNamedTuple(; α = row["params[4]"], ρ = row["params[5]"],
        η = reshape(stan_vector(row, "state_gp_eta", 45), 1, :),
        log_R_mean = [mean(log.(stan_vector(row, "R", 120)))])
    return VarNamedTuple(merge(v.data, (; rt)))
end

data = epinow2_data()
model = epinow2_gp_model(data)
draws = CSV.read(joinpath(@__DIR__, "epinow2", "results-gp", "check_draws.csv"),
    DataFrame)
enzyme = VecModel(model, DEFAULT_AD)
forward = VecModel(model, AutoForwardDiff())

checks = map(eachrow(draws)) do row
    values = stan_values_gp(row, data)
    tq = tracked_quantities(simulate(model, FromValues(values)))
    x = vector_parameters(enzyme, FromValues(values))
    lp, grad = lp_and_grad(enzyme, x)
    lp_fd, grad_fd = lp_and_grad(forward, x)
    (;
        draw = row.draw,
        Rt = relerr(vec(tq[:Rt]), stan_vector(row, "R", 120)),
        infections = relerr(vec(tq[:latent_infections]),
            stan_vector(row, "infections", 134)),
        reports = relerr(vec(tq[:expected_reports]),
            stan_vector(row, "reports", 120)),
        obs_reports = relerr(vec(tq[:expected_observed]),
            stan_vector(row, "obs_reports", 120)),
        lp_enzyme_vs_forwarddiff = abs(lp - lp_fd),
        grad_enzyme_vs_forwarddiff = relerr(grad, grad_fd),
    )
end |> DataFrame

out = joinpath(@__DIR__, "results-gp")
mkpath(out)
CSV.write(joinpath(out, "check.csv"), checks)
show(checks; allcols = true)
println()

Reactant.set_default_backend("cpu")
closed_form = epinow2_gp_model(epinow2_data(; families = (;
    gamma = censored_gamma_by_rate, lognormal = censored_lognormal)))
reactant = VecModel(closed_form, AutoReactant(DEFAULT_AD))
reactant_checks = map(eachrow(draws)) do row
    x = vector_parameters(enzyme, FromValues(stan_values_gp(row, data)))
    lp, grad = lp_and_grad(enzyme, x)
    lp_rx, grad_rx = lp_and_grad(reactant, x)
    (; draw = row.draw, lp_reactant_vs_enzyme = abs(lp_rx - lp),
        grad_reactant_vs_enzyme = relerr(grad_rx, grad))
end |> DataFrame
CSV.write(joinpath(out, "check-reactant.csv"), reactant_checks)
show(reactant_checks; allcols = true)
println()
