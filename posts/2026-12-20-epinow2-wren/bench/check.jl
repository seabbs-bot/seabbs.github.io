# Check the Wren model against EpiNow2 at the same parameter values, for
# EpiNow2's default Gaussian process on Rt and for the random walks that
# can replace it.
#
#   julia --project=. check.jl            # all three Rt models
#   julia --project=. check.jl gp         # one of gp, rw1 or rw7
#
# Each EpiNow2 fit gives five posterior draws with their Rt, infections and
# expected reports (`check_draws.csv`, from `epinow2/check_draws.R`): the
# default fit in `data/`, the random walks in `epinow2/results-rw1/` and
# `epinow2/results-rw7/`. At each draw the script checks the model against
# EpiNow2, its Enzyme gradient against ForwardDiff, the closed-form delays
# against CensoredDistributions, the Gaussian process weights against
# ApproximateGPs' `spectral_weights`, and the model optimised by WrenOpt
# against the model as written. It writes `check.csv` and, with the model
# under Reactant against Enzyme, `check-reactant.csv` to `results-wren/`
# for the Gaussian process and `results-rw1/` and `results-rw7/` for the
# random walks.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using Enzyme, ForwardDiff, Reactant, WrenOpt
using ADTypes: AutoForwardDiff
using ApproximateGPs: HilbertSpaceBasis, spectral_weights
using KernelFunctions: Matern32Kernel, with_lengthscale
import CensoredDistributions, Distributions

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))

const RT = isempty(ARGS) ? ("gp", "rw1", "rw7") : Tuple(ARGS)
const EPINOW2 = joinpath(@__DIR__, "epinow2")

# Each Rt model: its submodel for the data `d`, the EpiNow2 check draws and
# where its results go.
rt_models = Dict(
    "gp" => (; rt_model = d -> gp_log_R(d.priors.rt, d.gp_basis.ϕ,
            d.gp_basis.hsgp, 1),
        draws = joinpath(DATA_DIR, "check_draws.csv"),
        out = joinpath(@__DIR__, "results-wren")),
    "rw1" => (; rt_model = d -> random_walk_log_R(d.priors.rt,
            d.knots.daily, 1),
        draws = joinpath(EPINOW2, "results-rw1", "check_draws.csv"),
        out = joinpath(@__DIR__, "results-rw1")),
    "rw7" => (; rt_model = d -> random_walk_log_R(d.priors.rt,
            d.knots.weekly, 1),
        draws = joinpath(EPINOW2, "results-rw7", "check_draws.csv"),
        out = joinpath(@__DIR__, "results-rw7")),
)

# The reference delays: CensoredDistributions double interval censors the
# Distributions.jl families, through ComposableRecurrences' extension.
gamma_distribution(shape, rate) = Distributions.Gamma(shape, inv(rate))
lognormal_distribution(μ, σ) = Distributions.LogNormal(μ, σ)

# The Gaussian process weights from ComposableTimeSeries' `HSGP` block
# against ApproximateGPs' own, from a Matérn 3/2 kernel with magnitude α and
# length scale ρ, at the block's frequencies.
function gp_weights_error(values, data)
    haskey(values, @vn(rt.α)) || return missing
    α, ρ = values[@vn(rt.α)], values[@vn(rt.ρ)]
    kernel = α^2 * with_lengthscale(Matern32Kernel(), ρ)
    (; m, L) = data.gp_basis.hsgp
    ω = [π * j / 2L for j in 1:m]
    # Only the frequencies matter for the weights.
    basis = HilbertSpaceBasis([1.0], [0.0], reshape(ω, :, 1))
    weights = CTS.build(data.gp_basis.hsgp, (; ℓ = ρ, σ = α)).forward
    return relerr(weights, spectral_weights(basis, kernel))
end

data = epinow2_data()
reference_data = epinow2_data(; families = (;
    gamma = gamma_distribution, lognormal = lognormal_distribution))

for rt in RT
    spec = rt_models[rt]
    model = epinow2(data; rt_model = spec.rt_model(data))
    # As the fits run it.
    fast = optimize_model(epinow2(data;
        rt_model = without_copies(spec.rt_model(data))))
    draws = CSV.read(spec.draws, DataFrame)
    enzyme = VecModel(model, DEFAULT_AD)
    forward = VecModel(model, AutoForwardDiff())
    optimised = VecModel(fast, DEFAULT_AD)
    reference = VecModel(epinow2(reference_data;
        rt_model = spec.rt_model(reference_data)), DEFAULT_AD)

    checks = map(eachrow(draws)) do row
        values = stan_values(row, data)
        tq = tracked_quantities(simulate(model, FromValues(values)))
        x = vector_parameters(enzyme, FromValues(values))
        lp, grad = lp_and_grad(enzyme, x)
        lp_fd, grad_fd = lp_and_grad(forward, x)
        lp_opt, grad_opt = lp_and_grad(optimised, x)
        lp_ref, grad_ref = lp_and_grad(reference, x)
        μ, φ = tq[:expected_observed], inv(row["params[3]"]^2)
        reference_nb = Distributions.NegativeBinomial.(φ, φ ./ (φ .+ μ))
        negbin = logdensityof(NegativeBinomial2(μ, φ), data.cases) -
            sum(Distributions.logpdf.(reference_nb, data.cases))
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
            gp_weights_vs_approximategps = gp_weights_error(values, data),
            lp_enzyme_vs_forwarddiff = abs(lp - lp_fd),
            grad_enzyme_vs_forwarddiff = relerr(grad, grad_fd),
            lp_closed_form_vs_censoreddistributions = abs(lp - lp_ref),
            grad_closed_form_vs_censoreddistributions = relerr(grad, grad_ref),
            lp_wrenopt_vs_plain = abs(lp_opt - lp),
            grad_wrenopt_vs_plain = relerr(grad_opt, grad),
        )
    end |> DataFrame

    mkpath(spec.out)
    CSV.write(joinpath(spec.out, "check.csv"), checks)
    println("== ", rt)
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
    CSV.write(joinpath(spec.out, "check-reactant.csv"), reactant_checks)
    show(reactant_checks; allcols = true)
    println()
end
