# Check the Wren model against EpiNow2 at the same parameter values, and its
# Enzyme gradient against ForwardDiff.
#
#   julia --project=. check.jl
#
# `data/check_draws.csv` holds five posterior draws of the EpiNow2 fit with
# their Rt, infections and expected reports. The script writes
# `results-wren/check.csv`, with the model's closed-form delays also checked
# against CensoredDistributions, and `results-wren/check-reactant.csv` with
# the model under Reactant against Enzyme.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff
import CensoredDistributions, Distributions

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))

data = epinow2_data()
model = epinow2(data)
draws = CSV.read(joinpath(DATA_DIR, "check_draws.csv"), DataFrame)
enzyme = VecModel(model, DEFAULT_AD)
forward = VecModel(model, AutoForwardDiff())

# The reference delays: CensoredDistributions double interval censors the
# Distributions.jl families, through ComposableRecurrences' extension.
gamma_distribution(shape, rate) = Distributions.Gamma(shape, inv(rate))
lognormal_distribution(μ, σ) = Distributions.LogNormal(μ, σ)
reference = VecModel(epinow2(epinow2_data(; families = (;
    gamma = gamma_distribution, lognormal = lognormal_distribution))),
    DEFAULT_AD)

checks = map(eachrow(draws)) do row
    values = stan_values(row, data)
    tq = tracked_quantities(simulate(model, FromValues(values)))
    x = vector_parameters(enzyme, FromValues(values))
    lp, grad = lp_and_grad(enzyme, x)
    lp_fd, grad_fd = lp_and_grad(forward, x)
    lp_ref, grad_ref = lp_and_grad(reference, x)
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
        lp_closed_form_vs_censoreddistributions = abs(lp - lp_ref),
        grad_closed_form_vs_censoreddistributions = relerr(grad, grad_ref),
    )
end |> DataFrame

mkpath(joinpath(@__DIR__, "results-wren"))
CSV.write(joinpath(@__DIR__, "results-wren", "check.csv"), checks)
show(checks; allcols = true)
println()

Reactant.set_default_backend("cpu")
reactant = VecModel(model, AutoReactant(DEFAULT_AD))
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
