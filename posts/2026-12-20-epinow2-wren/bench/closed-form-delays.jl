# Double interval censored gamma and lognormal delays in closed form, for
# Reactant. CensoredDistributions builds on Distributions.jl, whose types take
# `Real` parameters, and Reactant traces numbers that are not `Real`.
#
# With a primary event uniform over one day, the censored CDF is
#   F_pc(t) = G(t) - G(t - 1),  G(t) = ∫_0^t F(x) dx,
# and the mass on day l is F_pc(l + 1) - F_pc(l). G has a closed form for
# both families:
#   gamma (shape k, scale θ):  G(t) = t P(k, t/θ) - k θ P(k + 1, t/θ),
#   lognormal (μ, σ):          G(t) = t Φ(z) - exp(μ + σ²/2) Φ(z - σ),
# with P the regularised lower incomplete gamma function and
# z = (log t - μ) / σ. ComposableRecurrences takes any type with a
# `delay_masses` method as a delay.
using SpecialFunctions: erfc, loggamma

struct CensoredGamma{T}
    shape::T
    scale::T
end
struct CensoredLogNormal{T}
    μ::T
    σ::T
end

censored_gamma_by_rate(shape, rate) = CensoredGamma(promote(shape, inv(rate))...)
censored_lognormal(μ, σ) = CensoredLogNormal(promote(μ, σ)...)

# P(a, x) from its power series, over a whole array at once.
# Speed: the loop over terms runs on arrays, so Reactant writes it out as
# array operations. A scalar function broadcast over the lags instead
# compiles to a loop over lags around a loop over terms, about 4,000
# iterations of a few operations each, and a GPU launches kernels for every
# one. 96 terms are exact to rounding for x below about 20, which covers
# these delays (x is at most the longest lag over the scale).
function regularised_gamma(a, x; terms = 96)
    term, total = one.(x), one.(x)
    for n in 1:terms
        term = term .* x ./ (a + n)
        total = total .+ term
    end
    return exp.(a .* log.(x) .- x .- loggamma(a + 1)) .* total
end
normal_cdf(z) = erfc(-z / sqrt(oftype(z, 2))) / 2

# G at the whole days `t ≥ 1`, as array operations.
function integrated_cdf(d::CensoredGamma, t)
    x = t ./ d.scale
    return t .* regularised_gamma(d.shape, x) .-
        d.shape .* d.scale .* regularised_gamma(d.shape + 1, x)
end
function integrated_cdf(d::CensoredLogNormal, t)
    z = (log.(t) .- d.μ) ./ d.σ
    return t .* normal_cdf.(z) .-
        exp(d.μ + d.σ^2 / 2) .* normal_cdf.(z .- d.σ)
end

function ComposableRecurrences.delay_masses(
        d::Union{CensoredGamma, CensoredLogNormal}, lags; width = 1)
    # G(0) = 0 is left out of the arithmetic, where its gradient is NaN.
    G = integrated_cdf(d, collect(1.0:lags))
    F = G .- vcat(zero(eltype(G)), G[1:(end - 1)])  # F_pc at 1, ..., lags
    return F .- vcat(zero(eltype(F)), F[1:(end - 1)])
end
