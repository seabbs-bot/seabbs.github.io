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
# where it converges. Each works on numbers clamped into its own range, and
# `ifelse` picks one, so Reactant traces the same code. On Reactant's arrays
# the loops run a fixed 96 terms and 64 fractions, exact to rounding for
# shapes up to about 100 (`delay-grid.jl`).
# Speed: on numbers they stop once the last step no longer counts.
function incomplete_gamma(a, x; terms = 96, fractions = 64)
    xs = min.(x, a + 1)
    term, total = one.(xs), one.(xs)
    for n in 1:terms
        term = term .* xs ./ (a + n)
        total = total .+ term
        converged(term ./ total) && break
    end
    P = exp.(a .* log.(xs) .- xs .- loggamma(a + 1)) .* total
    xc = max.(x, a + 1)
    tiny = 1e-300
    b = xc .+ 1 .- a
    c = one.(xc) ./ tiny
    d = one.(xc) ./ b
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
    Q = exp.(a .* log.(xc) .- xc .- loggamma(a)) .* h
    series = x .< a + 1
    return ifelse.(series, P, 1 .- Q), ifelse.(series, 1 .- P, Q)
end
# A step's relative change is below rounding, with room for the derivatives
# that dual numbers carry, which converge a little more slowly.
converged(change::Real) = abs(change) < eps(Float64) / 16
converged(change) = false
normal_cdf(z) = erfc(-z / sqrt(oftype(z, 2))) / 2

# At the whole days `t ≥ 1`: G(t) in closed form, which is accurate before
# the delay's bulk, the same form H(t) in the upper tail probabilities,
# which is accurate after it, with G(t) = t - mean - H(t), and whether `t`
# is past the bulk.
function integrated_cdf(d::CensoredGamma, t)
    k, θ = d.shape, d.scale
    x = t ./ θ
    P1, Q1 = incomplete_gamma(k, x)
    P2, Q2 = incomplete_gamma(k + 1, x)
    return t .* P1 .- k * θ .* P2, t .* Q1 .- k * θ .* Q2, x .>= k + 1
end
function integrated_cdf(d::CensoredLogNormal, t)
    m = exp(d.μ + d.σ^2 / 2)
    z = (log.(t) .- d.μ) ./ d.σ
    return t .* normal_cdf.(z) .- m .* normal_cdf.(z .- d.σ),
        t .* normal_cdf.(-z) .- m .* normal_cdf.(d.σ .- z), z .>= 0
end
delay_mean(d::CensoredGamma) = d.shape * d.scale
delay_mean(d::CensoredLogNormal) = exp(d.μ + d.σ^2 / 2)

const ClosedFormDelay = Union{CensoredGamma, CensoredLogNormal}

ComposableRecurrences.delay_masses(d::ClosedFormDelay, lags; width = 1) =
    censored_masses(d, lags)

# Speed: on the CPU each lag runs the loops on numbers, which is faster than
# on arrays. Reactant takes the arrays: a function broadcast over the lags
# would compile to a loop over lags around each loop over terms, and a GPU
# launches kernels for every iteration.
function cdf_parts(d::Union{CensoredGamma{<:Real}, CensoredLogNormal{<:Real}},
        t)
    parts = integrated_cdf.(Ref(d), t)
    return [p[1] for p in parts], [p[2] for p in parts], [p[3] for p in parts]
end
cdf_parts(d, t) = integrated_cdf(d, t)

# The masses on lags 0 to `lags - 1`, F_pc(l + 1) - F_pc(l). Before the bulk
# F_pc comes from G, and after it 1 - F_pc comes from H, so that the masses
# in either tail are differences of small numbers and never round below
# zero.
function censored_masses(d, lags)
    t = collect(1.0:lags)
    return masses_from_parts(d, t, cdf_parts(d, t)...)
end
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
    # Masses far into a tail can still round to just below zero among
    # subnormal numbers (about 1e-322), so they are kept at zero.
    m = ifelse.(previous(after0, false), falls, rises)
    return max.(m, zero(eltype(m)))
end

# == The masses' derivative by dual numbers, for Enzyme ==

# The masses and their Jacobian in the delay's two parameters.
function masses_and_jacobian(d, lags)
    a, b = getfield(d, 1), getfield(d, 2)
    dual = censored_masses(
        same_family(d, ForwardDiff.Dual(a, 1.0, 0.0),
            ForwardDiff.Dual(b, 0.0, 1.0)), lags)
    y = ForwardDiff.value.(dual)
    J = hcat(ForwardDiff.partials.(dual, 1), ForwardDiff.partials.(dual, 2))
    return y, J
end
same_family(::CensoredGamma, a, b) = CensoredGamma(a, b)
same_family(::CensoredLogNormal, a, b) = CensoredLogNormal(a, b)

function ER.augmented_primal(config, ::ER.Const{typeof(censored_masses)},
        RT::Type{<:ER.Duplicated}, d::ER.Active{<:ClosedFormDelay},
        lags::ER.Const)
    y, J = masses_and_jacobian(d.val, lags.val)
    ȳ = zero(y)
    primal = ER.needs_primal(config) ? y : nothing
    return ER.augmented_rule_return_type(config, RT)(primal, ȳ, (J, ȳ))
end
function ER.reverse(config, ::ER.Const{typeof(censored_masses)},
        ::Type{<:ER.Duplicated}, tape, d::ER.Active{D},
        lags::ER.Const) where {D <: ClosedFormDelay}
    J, ȳ = tape::Tuple{Matrix{Float64}, Vector{Float64}}
    return (D(J' * ȳ...), nothing)
end
