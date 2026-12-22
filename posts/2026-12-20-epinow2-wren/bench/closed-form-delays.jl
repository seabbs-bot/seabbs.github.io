# Double interval censored gamma and lognormal delays in closed form, the
# model's delays on the CPU and under Reactant. CensoredDistributions, which
# `check.jl` checks them against, builds on Distributions.jl, whose types
# take `Real` parameters, and Reactant traces numbers that are not `Real`.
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
#
# Speed, on the CPU: the masses' derivative in a delay's two parameters is
# one forward pass with two dual partials (the Enzyme rule at the end), in
# place of a reverse pass through the loops.
using SpecialFunctions: erfc, loggamma
import Enzyme.EnzymeRules as ER
import ForwardDiff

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

# P(a, x) and Q(a, x) = 1 - P(a, x), the regularised incomplete gamma
# functions, as Numerical Recipes computes them: a power series for P where
# x < a + 1 and a continued fraction (modified Lentz) for Q elsewhere, each
# where it converges. Both leave out the factor xᵃ exp(-x) / Γ(a + 1), which
# `integrated_cdf` works out once for the two shapes it needs. On Reactant's
# arrays the loops run a fixed 96 terms and 64 fractions, exact to rounding
# for shapes up to about 100 (`delay-grid.jl`).
# Speed: on numbers they stop once the last step no longer counts.
function gamma_series(a, x; terms = 96)
    term, total = one.(x), one.(x)
    for n in 1:terms
        term = term .* x ./ (a + n)
        total = total .+ term
        converged(term ./ total) && break
    end
    return total
end
function gamma_fraction(a, x; fractions = 64)
    tiny = 1e-300
    b = x .+ 1 .- a
    c = one.(x) ./ tiny
    d = one.(x) ./ b
    h = d
    for i in 1:fractions
        an = -i * (i - a)
        b = b .+ 2
        d = an .* d .+ b
        d = one.(d) ./ ifelse.(abs.(d) .< tiny, tiny, d)
        c = b .+ an ./ c
        c = ifelse.(abs.(c) .< tiny, tiny, c)
        h = h .* d .* c
        converged(d .* c .- 1) && break
    end
    return a .* h
end
# A step's relative change is below rounding, with room for the derivatives
# that dual numbers carry, which converge a little more slowly.
converged(change::Real) = abs(change) < eps(Float64) / 16
converged(change) = false
normal_cdf(z) = erfc(-z / sqrt(oftype(z, 2))) / 2

# At the whole days `t ≥ 1`, G(t) in closed form, which is accurate before
# the delay's bulk, and the same form H(t) in the upper tail probabilities,
# which is accurate after it, with G(t) = t - mean - H(t). `after_bulk` says
# which side `t` is on, and `constants` is what every day shares.
#
# For the gamma, with w = xᵏ exp(-x) / Γ(k + 1), the two shapes differ by w:
# P(k, x) = P(k + 1, x) + w and Q(k + 1, x) = Q(k, x) + w. Each side takes
# one loop, and adds, so it loses no accuracy.
constants(d::CensoredGamma) = loggamma(d.shape + 1)
gamma_weight(d, x, c) = exp.(d.shape .* log.(x) .- x .- c)
function lower_integral(d::CensoredGamma, t, c)
    k, θ = d.shape, d.scale
    x = t ./ θ
    w = gamma_weight(d, x, c)
    P2 = w .* x ./ (k + 1) .* gamma_series(k + 1, x)
    return t .* (P2 .+ w) .- k * θ .* P2
end
function upper_integral(d::CensoredGamma, t, c)
    k, θ = d.shape, d.scale
    x = t ./ θ
    w = gamma_weight(d, x, c)
    Q1 = w .* gamma_fraction(k, x)
    return t .* Q1 .- k * θ .* (Q1 .+ w)
end
after_bulk(d::CensoredGamma, t) = t ./ d.scale .>= d.shape + 1

constants(d::CensoredLogNormal) = delay_mean(d)
standardise(d, t) = (log.(t) .- d.μ) ./ d.σ
function lower_integral(d::CensoredLogNormal, t, m)
    z = standardise(d, t)
    return t .* normal_cdf.(z) .- m .* normal_cdf.(z .- d.σ)
end
function upper_integral(d::CensoredLogNormal, t, m)
    z = standardise(d, t)
    return t .* normal_cdf.(-z) .- m .* normal_cdf.(d.σ .- z)
end
after_bulk(d::CensoredLogNormal, t) = standardise(d, t) .>= 0

delay_mean(d::CensoredGamma) = d.shape * d.scale
delay_mean(d::CensoredLogNormal) = exp(d.μ + d.σ^2 / 2)

const ClosedFormDelay{T} = Union{CensoredGamma{T}, CensoredLogNormal{T}}

ComposableRecurrences.delay_masses(d::ClosedFormDelay, lags; width = 1) =
    censored_masses(d, lags)

# The masses on lags 0 to `lags - 1`, F_pc(l + 1) - F_pc(l). Before the bulk
# F_pc comes from G, and after it 1 - F_pc comes from H, so that the masses
# in either tail are differences of small numbers and never round below
# zero. Masses far into a tail can still round to just below zero among
# subnormal numbers (about 1e-322), so they are kept at zero.
#
# Speed: on the CPU one loop over the days works out only the side of the
# bulk each day is on, and allocates only its result.
function censored_masses(d::ClosedFormDelay{T}, lags) where {T <: Real}
    masses = Vector{T}(undef, lags)
    c, mean = constants(d), delay_mean(d)
    # Yesterday's integral, and its F_pc, or 1 - F_pc if `upper`.
    integral, tail = zero(T), zero(T)
    after, upper = false, false
    for t in 1:lags
        was_after, was_upper = after, upper
        after = after_bulk(d, t)
        today = after ? upper_integral(d, t, c) : lower_integral(d, t, c)
        change = after && !was_after ? t - mean - today - integral :
            today - integral
        upper = was_after
        # On the first day past the bulk, F_pc takes one step from each side.
        yesterday = upper && !was_upper ? 1 - tail : tail
        masses[t] = max(upper ? yesterday - change : change - yesterday,
            zero(T))
        integral, tail = today, change
    end
    return masses
end
# Reactant takes arrays: a loop over the days would compile to a loop around
# each loop over terms, and a GPU launches kernels for every iteration. So
# both sides are worked out for every day and `ifelse` picks one, each on
# days clamped to its own side, where its loop converges.
function censored_masses(d, lags)
    t = collect(1.0:lags)
    after = after_bulk(d, t)
    c = constants(d)
    edge = bulk_edge(d)
    G = lower_integral(d, min.(t, edge), c)
    H = upper_integral(d, max.(t, edge), c)
    return masses_from_parts(d, t, G, H, after)
end
bulk_edge(d::CensoredGamma) = (d.shape + 1) * d.scale
bulk_edge(d::CensoredLogNormal) = exp(d.μ)
function masses_from_parts(d, t, G, H, after)
    # G(0) = 0 is left out of the arithmetic, where its gradient is NaN.
    previous(x, x0) = vcat(x0, x[1:(end - 1)])
    after0 = previous(after, false)
    survival = H .- previous(H, zero(eltype(H)))         # 1 - F_pc, after
    G0 = previous(G, zero(eltype(G)))
    F = ifelse.(after0, 1 .- survival,
        ifelse.(after, t .- delay_mean(d) .- H .- G0, G .- G0))
    S = ifelse.(after0, survival, 1 .- F)
    rises = F .- previous(F, zero(eltype(F)))
    falls = previous(S, one(eltype(S))) .- S
    m = ifelse.(previous(after0, false), falls, rises)
    return max.(m, zero(eltype(m)))
end

# == The masses' derivative by dual numbers, for Enzyme ==

# The masses as dual numbers, which carry their derivatives in the delay's
# two parameters.
function dual_masses(d::D, lags) where {D <: ClosedFormDelay}
    a, b = getfield(d, 1), getfield(d, 2)
    return censored_masses(same_family(d, ForwardDiff.Dual(a, 1.0, 0.0),
        ForwardDiff.Dual(b, 0.0, 1.0)), lags)
end
same_family(::CensoredGamma, a, b) = CensoredGamma(a, b)
same_family(::CensoredLogNormal, a, b) = CensoredLogNormal(a, b)

# Speed: the masses, their adjoint and the duals are all it allocates.
function ER.augmented_primal(config, ::ER.Const{typeof(censored_masses)},
        RT::Type{<:ER.Duplicated}, d::ER.Active{<:ClosedFormDelay},
        lags::ER.Const)
    duals = dual_masses(d.val, lags.val)
    y = ForwardDiff.value.(duals)
    ȳ = zero(y)
    primal = ER.needs_primal(config) ? y : nothing
    return ER.augmented_rule_return_type(config, RT)(primal, ȳ, (duals, ȳ))
end
function ER.reverse(config, ::ER.Const{typeof(censored_masses)},
        ::Type{<:ER.Duplicated}, (duals, ȳ), d::ER.Active{D},
        lags::ER.Const) where {D <: ClosedFormDelay}
    ā, b̄ = 0.0, 0.0
    for (dual, w) in zip(duals, ȳ)
        ā += w * ForwardDiff.partials(dual, 1)
        b̄ += w * ForwardDiff.partials(dual, 2)
    end
    return (D(ā, b̄), nothing)
end
