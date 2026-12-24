# WrenDists' own gamma and lognormal delays as delays for
# ComposableRecurrences, so the model's delays are the types it uses for
# priors, on the CPU and under Reactant. `delay-grid.jl` checks them.
#
# On the CPU a delay becomes Distributions.jl's own type, and
# CensoredDistributions works out the masses and their gradients. Those types
# reject Reactant's numbers, so for them this has the closed forms, written
# with arrays.
module WrenDelays

import CensoredDistributions, ComposableRecurrences, Distributions
using SpecialFunctions: erfc, erfcx, loggamma
using WrenDists: Gamma, LogNormal

const WrenDelay = Union{Gamma, LogNormal}

# == On the CPU ==

ComposableRecurrences.delay_masses(d::Gamma{<:Real, <:Real}, lags;
    width = 1) = ComposableRecurrences.delay_masses(
    Distributions.Gamma(d.α, d.θ; check_args = false), lags; width)
ComposableRecurrences.delay_masses(d::LogNormal{<:Real, <:Real}, lags;
    width = 1) = ComposableRecurrences.delay_masses(
    Distributions.LogNormal(d.μ, d.σ; check_args = false), lags; width)

# == Under Reactant ==

# With G(t) = t F(t) - E[X; X ≤ t], the integral of the CDF up to t, the CDF
# with a primary event uniform over a lag is the change in G over that lag,
# and each mass is the change in that CDF.
function ComposableRecurrences.delay_masses(d::WrenDelay, lags; width = 1)
    t = width .* collect(1.0:lags)
    F, expectation = cdf_and_expectation(d, t)
    G = t .* F .- expectation
    censored = change(G) ./ width
    # Once the delay is over the CDF is one but for rounding, and its gradient
    # is two terms that cancel. So there it is one exactly, with no gradient.
    return max.(change(ifelse.(censored .> 1 - 1e-11, one(eltype(F)),
        censored)), 0.0)
end
change(x) = x .- vcat(zero(x[1:1]), x[1:(end - 1)])

# The regularised lower incomplete gamma function as its power series, whose
# terms are all positive. 300 terms are enough up to x = 175, and past that
# the function is one to rounding for shapes up to 60. Larger shapes give NaN.
# Speed: as arrays, because a loop would be compiled term by term.
function lower_gamma(a, x)
    y = min.(x, 175.0)
    terms = cumsum(log.(y' ./ (a .+ collect(1.0:300.0))); dims = 1)
    P = gamma_weight(a, y) .* (1 .+ vec(sum(exp.(terms); dims = 1)))
    return ifelse.((x .> 175) .& (a > 60), oftype(a, NaN), min.(P, one(a)))
end
gamma_weight(a, x) = exp.(a .* log.(x) .- x .- loggamma(a + 1))
normal_cdf(z) = erfc(-z / √2) / 2

# The CDF and the partial expectation E[X; X ≤ t] at positive times.
function cdf_and_expectation(d::Gamma, t)
    x = t ./ d.θ
    F = lower_gamma(d.α, x)
    return F, d.α * d.θ .* (F .- gamma_weight(d.α, x))
end
function cdf_and_expectation(d::LogNormal, t)
    z = (log.(t) .- d.μ) ./ d.σ
    return normal_cdf.(z), lognormal_expectation.(d.μ, d.σ, t, z)
end
# This is exp(μ + σ²/2) Φ(z - σ), whose first factor overflows for a large σ
# while the second goes to zero. Below z = σ the scaled `erfcx` joins them.
lognormal_expectation(μ, σ, t, z) = ifelse(z < σ,
    t * exp(-z^2 / 2) * scaled_erfc((σ - z) / √2) / 2,
    exp(min(μ + σ^2 / 2, log(t))) * normal_cdf(z - σ))
# Reactant's `erfcx` overflows, so past 20 this is the asymptotic series. Both
# sides are worked out, so the one not used must stay finite too.
function scaled_erfc(x)
    y = max(x, 20.0)
    u = inv(2 * y^2)
    series = (1 - u * (1 - 3u * (1 - 5u * (1 - 7u)))) / (y * √π)
    return ifelse(x > 20, series, erfcx(clamp(x, 0.0, 20.0)))
end

end
