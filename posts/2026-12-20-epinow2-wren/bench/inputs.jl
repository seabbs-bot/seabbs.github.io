# The data and priors of the EpiNow2 baseline, read from `data/spec.json`
# and `data/cases.csv`, which the R scripts in `epinow2/` write.
using CSV, DataFrames, Dates, JSON
using ComposableRecurrences
using ApproximateGPs: HilbertSpaceApproximation, HilbertSpaceBasis
using KernelFunctions: Matern32Kernel
using ReparameterisedDistributions: reparameterise, native
using LinearAlgebra: I
using Random: AbstractRNG
using SpecialFunctions: erfc, erfcinv
import Distributions, WrenDists, WrenDists.Plaice

const DATA_DIR = joinpath(@__DIR__, "data")

# EpiNow2 weights each delay parameter's normal prior by `w`, which is a
# normal prior with its standard deviation divided by √w. Parameters with a
# lower bound of zero get the normal truncated there, Wren's HalfNormal(μ, σ).
function weighted_prior(p, weight)
    σ = p["sd"] / sqrt(weight)
    return p["lower"] === nothing ? Normal(p["mean"], σ) :
        HalfNormal(p["mean"], σ)
end

# Wren's distributions from the parameters EpiNow2 samples.
# They are functions because Enzyme fails on a model whose priors hold a type.
gamma_delay(shape, rate) = Gamma(shape, inv(rate))
lognormal_delay(meanlog, sdlog) = LogNormal(meanlog, sdlog)

function delay_prior(d, family, names)
    w = get(d, "prior_weight", 1)
    a, b = (weighted_prior(d["params"][n], w) for n in names)
    return (; family, a, b)
end

# A log normal cut at `upper`, as EpiNow2's Gaussian process length scale
# prior `LogNormal(mean = 21, sd = 7, max = 60)`. The density leaves out the
# normalising constant, which does not depend on the parameters, and the
# bounds come from the transform.
struct UpperTruncatedLogNormal{T <: Number} <: WrenDists.UnivariateDist
    μ::T
    σ::T
    upper::T
end
Wren.logdensityof(d::UpperTruncatedLogNormal, x::Number) =
    logdensityof(LogNormal(d.μ, d.σ), x)
Plaice.scalar_to_scalar_bijector(d::UpperTruncatedLogNormal) =
    Plaice.Untruncate(zero(d.upper), d.upper)
function Base.rand(rng::AbstractRNG, d::UpperTruncatedLogNormal)
    p = rand(rng) * erfc(-((log(d.upper) - d.μ) / d.σ) / √2) / 2
    return exp(d.μ - d.σ * √2 * erfcinv(2p))
end

# A fixed steps × days indicator with a one on the day each random walk step
# lands. A step every day is the identity, which costs nothing to copy.
function knot_indicator(knots, days)
    knots == 1:days && return I(days)
    return Float64[t == k for k in knots, t in 1:days]
end

# EpiNow2's Gaussian process on the daily changes in log Rt: a basis ×
# days matrix and the block that weights it. The changes are at points 1 to
# n - 1, and ApproximateGPs.jl places the Hilbert space basis around them
# with EpiNow2's number of functions and boundary factor. Summing the
# changes from zero is summing the basis, so log Rt is one product with the
# summed basis. ComposableTimeSeries.jl's `HSGP` block, over the same n - 1
# points, gives the weights.
# Speed: built once, on plain numbers, so the model never sees it.
function gp_basis(gp)
    @assert only(gp["nu"]) == 1.5 && only(gp["diff"]) == 1
    m, n = only(gp["M"]), only(gp["n_free"])
    c = only(gp["boundary_scale"])
    points = collect(1.0:(n - 1))
    basis = HilbertSpaceBasis(HilbertSpaceApproximation(; m, c), points)
    ϕ = permutedims(basis(points))  # basis × points
    hsgp = CTS.HSGP(Matern32Kernel(); m, n = n - 1, c)
    return (; ϕ = hcat(zeros(m), cumsum(ϕ; dims = 2)), hsgp)
end

# EpiNow2 takes log normal priors by their mean and sd.
# ReparameterisedDistributions gives the same distribution in its native
# parameters, the meanlog and sdlog the model uses.
by_moments(p) = native(reparameterise(Distributions.LogNormal;
    mean = Float64(p["mean"]), sd = Float64(p["sd"])))

function epinow2_data(;
        spec = JSON.parsefile(joinpath(DATA_DIR, "spec.json")),
        cases = CSV.read(joinpath(DATA_DIR, "cases.csv"), DataFrame))
    gt, rep = spec["generation_time"], spec["reporting_delay"]["components"]
    inc, rd, tr = rep["incubation_period"], rep["reporting_delay"],
        spec["truncation"]
    rt, obs = spec["rt"], spec["observation"]
    pop = spec["infections"]["population"]
    gp, walk = rt["gaussian_process"], rt["random_walk"]
    α = gp["alpha_prior"]
    # Rt on the first day, LogNormal(mean = 2, sd = 0.1), and the length
    # scale, LogNormal(mean = 21, sd = 7) cut at 60.
    R1 = by_moments(rt["initial"]["by_moments"])
    ρ = by_moments(gp["rho_prior"]["by_moments"])
    names = ("meanlog", "sdlog")

    priors = (;
        rt = (;
            log_R1 = Normal(R1.μ, R1.σ),
            α = HalfNormal(α["mean"], α["sd"]),
            ρ = UpperTruncatedLogNormal(ρ.μ, ρ.σ,
                Float64(gp["rho_prior"]["upper"])),
            step_sd = HalfNormal(walk["step_sd_prior"]["mean"],
                walk["step_sd_prior"]["sd"]),
        ),
        generation_time = delay_prior(gt, gamma_delay, ("shape", "rate")),
        reporting = (;
            incubation = delay_prior(inc, lognormal_delay, names),
            reporting = delay_prior(rd, lognormal_delay, names),
        ),
        truncation = delay_prior(tr, lognormal_delay, names),
        log_I0_sd = Float64(spec["infections"]["initial_infections"]["sd"]),
        fraction_observed = HalfNormal(
            obs["ascertainment"]["mean"], obs["ascertainment"]["sd"]),
        dispersion = HalfNormal(0.0, obs["overdispersion"]["sd"]),
        # Each population as a multiple of its prior mean.
        population = HalfNormal(1.0, pop["sd"] / pop["mean"]),
        pop_floor = Float64(pop["pop_floor"]),
    )

    days = nrow(cases)
    knots = (; daily = knot_indicator(Int.(walk["knots"]["daily"]), days),
        weekly = knot_indicator(Int.(walk["knots"]["weekly"]), days))
    lags = (;
        generation = gt["pmf_length"],
        incubation = inc["pmf_length"],
        reporting = rd["pmf_length"],
        total = spec["reporting_delay"]["combined_max"] + 1,
        truncation = tr["pmf_length"],
    )
    return (;
        cases = reshape(Float64.(cases.confirm), 1, :),
        dates = Date.(cases.date),
        population_mean = [Float64(pop["mean"])],
        seeding_time = spec["time"]["seeding_time"],
        priors, lags,
        log_I0_mean = [spec["infections"]["initial_infections"]["mean_value"]],
        gp_basis = gp_basis(gp),
        knots,
        weekday = Int.(obs["day_of_week"]["day_of_week"]),
    )
end
