# EpiNow2's default Rt process as a Wren submodel: a Hilbert space
# approximate Gaussian process (Riutort-Mayol et al. 2023) with a Matérn 3/2
# kernel on the daily changes in log Rt.
#
# Speed: the basis is fixed, so it is built once outside the model. Inside
# the model the process is one matrix product, with nothing indexed, so
# Reactant can trace it.
using Wren, Wren.Dists
using LinearAlgebra: I
using Random: AbstractRNG
using Statistics: mean
using SpecialFunctions: erfc, erfcinv
import WrenDists, WrenDists.Plaice
using JSON

# == The basis, built once ==

# The Laplacian eigenfunctions on `centre ± L` at the time points `t`, as a
# basis × points matrix, and their frequencies.
function hilbert_basis(t, m, L)
    centre = (first(t) + last(t)) / 2
    ω = [π * j / 2L for j in 1:m]
    ϕ = sin.(ω .* (t' .- centre .+ L)) ./ sqrt(L)
    return (; ϕ, ω)
end

# EpiNow2's Gaussian process acts on the daily changes in log Rt. A change on
# each of days 2 to n, summed from zero, is the basis summed over its points,
# so the walk is one product with the summed basis.
function gp_walk_basis(days, m, c)
    points = 1:(days - 1)
    L = c * (days - 2) / 2  # c times the half-range of the points
    (; ϕ, ω) = hilbert_basis(points, m, L)
    return (; ϕ = hcat(zeros(m), cumsum(ϕ; dims = 2)), ω)
end

# == The submodel ==

# The square root of the Matérn 3/2 spectral density, with magnitude α and
# length scale ρ, at the frequencies ω.
matern32(α, ρ, ω) = @. 2α * (√3 / ρ)^1.5 / (3 / ρ^2 + ω^2)

# A Hilbert space Gaussian process on the changes in log Rt, centred as the
# random walk is: the mean of log Rt over the observed days is the
# parameter, and its prior keeps the prior of R1.
@wren function centred_gp_log_R(prior, basis, strata)
    α ~ prior.α
    ρ ~ prior.ρ
    @iid η ~ Normal(0.0, 1.0) size = (strata, length(basis.ω))
    walk = (η .* matern32(α, ρ, basis.ω)') * basis.ϕ
    shift = vec(mean(walk; dims = 2))
    log_R_mean ~ MvNormalScale(prior.log_R1.μ .+ shift, prior.log_R1.σ * I)
    return log_R_mean .+ walk .- shift
end

# == EpiNow2's length scale prior ==

# A log normal cut at `upper`, as EpiNow2's `LogNormal(mean = 21, sd = 7,
# max = 60)`. The density leaves out the normalising constant, which does
# not depend on the parameters, and the bounds come from the transform.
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

# == Inputs from EpiNow2 ==

# The basis size, boundary factor and priors that EpiNow2 chose from
# `gp_opts()`, read from the Stan data of the EpiNow2 fit.
function epinow2_gp(rt_prior;
        file = joinpath(@__DIR__, "epinow2", "results-gp", "stan_data.json"))
    s = JSON.parsefile(file)
    @assert only(s["gp_kernel"]) == 2 && only(s["gp_nu"]) == 1.5
    @assert only(s["gp_diff"]) == 1
    days, m, c = only(s["gp_n_free"]), only(s["gp_M"]),
        only(s["gp_boundary_scale"])
    p, v = s["prior_dist_params"], s["params_variable_lookup"]
    α, ρ = v[s["param_id_alpha"]], v[s["param_id_rho"]]
    @assert s["prior_dist"][α] == 2 && s["prior_dist"][ρ] == 0
    prior = (; log_R1 = rt_prior.log_R1,
        α = HalfNormal(p[2α - 1], p[2α]),
        ρ = UpperTruncatedLogNormal(p[2ρ - 1], p[2ρ],
            Float64(s["params_upper"][ρ])))
    return (; prior, basis = gp_walk_basis(days, m, c))
end
