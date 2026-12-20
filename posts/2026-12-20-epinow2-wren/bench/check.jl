# Check the Wren model against EpiNow2 at the same parameter values, and its
# Enzyme gradient against ForwardDiff.
#
#   julia --project=. check.jl
#
# `data/check_draws.csv` holds five posterior draws of the EpiNow2 fit with
# their Rt, infections and expected reports. The script writes
# `results-wren/check.csv`, and `results-wren/check-reactant.csv` with the
# closed-form delays under Reactant against Enzyme and CensoredDistributions.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))

data = epinow2_data()
model = epinow2(data)
draws = CSV.read(joinpath(DATA_DIR, "check_draws.csv"), DataFrame)
enzyme = VecModel(model, DEFAULT_AD)
forward = VecModel(model, AutoForwardDiff())

checks = map(eachrow(draws)) do row
    values = stan_values(row, data)
    tq = tracked_quantities(simulate(model, FromValues(values)))
    x = vector_parameters(enzyme, FromValues(values))
    lp, grad = lp_and_grad(enzyme, x)
    lp_fd, grad_fd = lp_and_grad(forward, x)
    μ, φ = tq[:expected_observed], inv(row["params[3]"]^2)
    negbin = logdensityof(NegativeBinomial2(μ, φ), data.cases) - sum(
        Distributions.logpdf.(Distributions.NegativeBinomial.(φ, φ ./ (φ .+ μ)),
            data.cases))
    (;
        draw = row.draw,
        Rt = relerr(vec(tq[:Rt]), stan_vector(row, "R", 120)),
        infections = relerr(vec(tq[:latent_infections]),
            stan_vector(row, "infections", 134)),
        reports = relerr(vec(tq[:expected_reports]),
            stan_vector(row, "reports", 120)),
        obs_reports = relerr(vec(tq[:expected_observed]),
            stan_vector(row, "obs_reports", 120)),
        negbin_vs_distributions = abs(negbin),
        lp_enzyme_vs_forwarddiff = abs(lp - lp_fd),
        grad_enzyme_vs_forwarddiff = relerr(grad, grad_fd),
    )
end |> DataFrame

mkpath(joinpath(@__DIR__, "results-wren"))
CSV.write(joinpath(@__DIR__, "results-wren", "check.csv"), checks)
show(checks; allcols = true)
println()

Reactant.set_default_backend("cpu")
closed_form = epinow2(epinow2_data(; families = (;
    gamma = censored_gamma_by_rate, lognormal = censored_lognormal)))
reactant = VecModel(closed_form, AutoReactant(DEFAULT_AD))
reactant_checks = map(eachrow(draws)) do row
    x = vector_parameters(enzyme, FromValues(stan_values(row, data)))
    lp, grad = lp_and_grad(enzyme, x)
    lp_rx, grad_rx = lp_and_grad(reactant, x)
    (; draw = row.draw, lp_reactant_vs_enzyme = abs(lp_rx - lp),
        grad_reactant_vs_enzyme = relerr(grad_rx, grad))
end |> DataFrame
CSV.write(joinpath(@__DIR__, "results-wren", "check-reactant.csv"),
    reactant_checks)
show(reactant_checks; allcols = true)
println()
