# Closed forms for WrenDists' own gamma and lognormal delays, so the model's
# delays are the types it uses for priors, on the CPU and under Reactant.
#
# This is written to become a CensoredDistributions extension for WrenDists.
# It gives the two types what CensoredDistributions asks of a delay with a
# uniform primary event: the CDF, the partial expectation E[X; X ≤ t] and a
# `convolved_cdf` method. `delay-grid.jl` checks them against Distributions.jl.
# It needs CensoredDistributions 7fd81a7, the commit in `Project.toml`, as it
# reads the private field `convolved`, which d3af1ea and later do not have.
module CensoredDistributionsWrenDistsExt

import ComposableRecurrences, Distributions, ForwardDiff
import ConvolvedDistributions as Convolved
import Enzyme.EnzymeRules as Rules
using CensoredDistributions: CensoredDistributions, PrimaryCensored,
    double_interval_censored
using ConvolvedDistributions: AnalyticalSolver
using Distributions: Uniform, cdf
using SpecialFunctions: erfc, erfcx, loggamma
using WrenDists: WrenDists, Gamma, LogNormal, select

const WrenDelay = Union{Gamma, LogNormal}
Base.minimum(::WrenDelay) = 0.0
Base.maximum(::WrenDelay) = Inf
Distributions.params(d::Gamma) = (d.α, d.θ)
Distributions.params(d::LogNormal) = (d.μ, d.σ)
Distributions.partype(d::WrenDelay) =
    promote_type(typeof.(Distributions.params(d))...)
Distributions.logpdf(d::WrenDelay, x::Real) = WrenDists.logdensityof(d, x)
Distributions.pdf(d::WrenDelay, x::Real) = exp(Distributions.logpdf(d, x))

# == The CDF and the partial expectation at positive times ==

# The regularised lower incomplete gamma function. WrenDists has it for
# numbers, and stops each expansion once it has converged.
lower_gamma(a::Real, x) = exp.(WrenDists.loggammap.(a, x))
# Reactant's numbers are not `Real`. For them it is the power series, whose
# terms are all positive. 300 terms are enough up to x = 175, and past that
# the function is one to rounding for shapes up to 60. Larger shapes give NaN
# there, as WrenDists does past its own limit.
# Speed: as arrays, because a loop would be compiled term by term.
function lower_gamma(a, x)
    y = min.(x, 175.0)
    terms = cumsum(log.(y' ./ (a .+ collect(1.0:300.0))); dims = 1)
    P = gamma_weight(a, y) .* (1 .+ vec(sum(exp.(terms); dims = 1)))
    return ifelse.((x .> 175) .& (a > 60), oftype(a, NaN), min.(P, one(a)))
end
gamma_weight(a, x) = exp.(a .* log.(x) .- x .- loggamma(a + 1))
normal_cdf(z) = erfc(-z / √2) / 2

# Both at once, as they share most of their work.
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
lognormal_expectation(μ, σ, t, z) = select(z < σ,
    () -> t * exp(-z^2 / 2) * scaled_erfc((σ - z) / √2) / 2,
    () -> exp(min(μ + σ^2 / 2, log(t))) * normal_cdf(z - σ))
scaled_erfc(x::Real) = erfcx(x)
# Reactant's `erfcx` overflows, so past 20 this is the asymptotic series. Both
# sides are worked out, so the one not used must stay finite too.
function scaled_erfc(x)
    y = max(x, 20.0)
    u = inv(2 * y^2)
    series = (1 - u * (1 - 3u * (1 - 5u * (1 - 7u)))) / (y * √π)
    return ifelse(x > 20, series, erfcx(clamp(x, 0.0, 20.0)))
end

at(d, t, i) = t > 0 ? sum(cdf_and_expectation(d, [t])[i]) :
    zero(Distributions.partype(d))
Distributions.cdf(d::WrenDelay, t::Real) = at(d, t, 1)
Convolved.partial_expectation(d::WrenDelay) = t -> at(d, t, 2)

# == The CDF with a primary event uniform over a window ==

# With G(t) = t F(t) - E[X; X ≤ t], the integral of the CDF up to t, the
# censored CDF is (G(x) - G(x - width)) / width.
# Speed: windows that meet share an end, and each end is worked out once.
function window_cdf(d, width, x)
    ends = window_ends(width, x)
    F, expectation = cdf_and_expectation(d, ends)
    G = vcat(zero(eltype(F)), ends .* F .- expectation)
    place(t) = searchsortedlast(ends, t) + 1
    censored = (G[place.(x)] .- G[place.(x .- width)]) ./ width
    return ifelse.(x .== Inf, one(eltype(F)), settle(censored))
end
# Once the delay is over the CDF is one but for rounding, and its gradient is
# two terms that cancel. Compiled by Reactant, a later clamp at one can cut
# only one of them. So there it is one exactly, with no gradient.
settle(F::AbstractVector{<:Real}) = F
settle(F) = ifelse.(F .> 1 - 1e-11, one(eltype(F)), F)

window_ends(width, x) =
    unique!(sort!(filter!(t -> 0 < t < Inf, vcat(x, x .- width))))
Rules.inactive(::typeof(window_ends), args...) = nothing

const Pair = Tuple{Uniform, WrenDelay}
Convolved.convolved_cdf(::Convolved.Convolved, (primary, delay)::Pair,
    x::AbstractVector{<:Real}, ::AnalyticalSolver) =
    window_cdf(delay, maximum(primary) - minimum(primary),
        x .- minimum(primary))
Convolved.convolved_cdf(d::Convolved.Convolved, pair::Pair, x::Real,
    solver::AnalyticalSolver) =
    sum(Convolved.convolved_cdf(d, pair, [x], solver))

# CensoredDistributions works out the days of a delay together only for a list
# of Distributions.jl's types, so this adds Wren's.
# Speed: neighbouring days share their CDFs, and Reactant compiles one series.
CensoredDistributions._batched_cdf(d::PrimaryCensored{<:WrenDelay, <:Uniform},
    x::AbstractVector) = numbers(cdf(d.convolved, x))
# CensoredDistributions reads the values one by one, which Reactant allows for
# a vector of traced numbers but not for a traced vector.
numbers(F::AbstractVector{<:Real}) = F
numbers(F) = [sum(F[i:i]) for i in eachindex(F)]

# == Masses by lag, for ComposableRecurrences ==

ComposableRecurrences.delay_masses(d::WrenDelay, lags; width = 1) =
    censored_masses(d, lags, width)

censored_masses(d, lags, width) = ComposableRecurrences.delay_masses(
    double_interval_censored(d, Uniform(0.0, Float64(width));
        interval = Float64(width)), lags; width)

# Speed: a delay has two parameters, so for Enzyme one forward pass with dual
# numbers gives both derivatives, in place of a reverse pass through the loops.
function Rules.augmented_primal(config, ::Rules.Const{typeof(censored_masses)},
        RT::Type{<:Rules.Duplicated}, d::Rules.Active{<:WrenDelay},
        lags::Rules.Const, width::Rules.Const)
    a, b = Distributions.params(d.val)
    duals = censored_masses(same_family(d.val, ForwardDiff.Dual(a, 1.0, 0.0),
        ForwardDiff.Dual(b, 0.0, 1.0)), lags.val, width.val)
    masses = ForwardDiff.value.(duals)
    adjoint = zero(masses)
    primal = Rules.needs_primal(config) ? masses : nothing
    return Rules.augmented_rule_return_type(config, RT)(
        primal, adjoint, (duals, adjoint))
end
function Rules.reverse(config, ::Rules.Const{typeof(censored_masses)},
        ::Type{<:Rules.Duplicated}, (duals, adjoint),
        d::Rules.Active{<:WrenDelay}, lags::Rules.Const, width::Rules.Const)
    partial(i) = sum(((m, w),) -> w * ForwardDiff.partials(m, i),
        zip(duals, adjoint); init = 0.0)
    return (same_family(d.val, partial(1), partial(2)), nothing, nothing)
end
same_family(::Gamma, a, b) = Gamma(a, b)
same_family(::LogNormal, a, b) = LogNormal(a, b)

end
