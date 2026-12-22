# A gamma that takes any number type, so CensoredDistributions' closed form
# traces under Reactant. The incomplete gamma is its power series written on
# arrays, as a loop over scalars unrolls into a program XLA takes minutes to
# compile. 200 terms are enough while P(a, x) has not yet reached one.
using CensoredDistributions, ConvolvedDistributions, Distributions, Enzyme
using Reactant, SpecialFunctions
using ComposableRecurrences: delay_masses
Reactant.set_default_backend("cpu")
const CvD = ConvolvedDistributions
struct AnyGamma{T} <: ContinuousUnivariateDistribution; shape::T; scale::T; end
function lower_gamma(a, x)
    series = 1 + sum(exp.(cumsum(log.(x ./ (a .+ collect(1.0:200.0))))))
    return min(exp(a * log(x) - x - loggamma(a + 1)) * series, one(a))
end
Distributions.cdf(d::AnyGamma, x::Real) =
    x > 0 ? lower_gamma(d.shape, x / d.scale) : zero(d.shape)
Distributions.params(d::AnyGamma) = (d.shape, d.scale)
Distributions.partype(::AnyGamma{T}) where {T} = T
Base.minimum(::AnyGamma) = 0.0
Base.maximum(::AnyGamma) = Inf
function CvD.partial_expectation(d::AnyGamma)
    shifted = AnyGamma(d.shape + 1, d.scale)
    return t -> d.shape * d.scale * cdf(shifted, t)
end
CvD.convolved_cdf(::CvD.Convolved, c::Tuple{Uniform, AnyGamma}, x::Real,
    ::AnalyticalSolver) =
    CvD.uniform_window_cdf(c[2], c[1], x, CvD.partial_expectation(c[2]))
masses(D, k, θ) = delay_masses(double_interval_censored(D(k, θ),
    Uniform(0.0, 1.0); interval = 1.0), 15)
p = [1.4, 2.6]; w = collect(1.0:15.0)
stackit(v) = reduce(vcat, [Reactant.broadcast_to_size(x, (1,)) for x in v])
f(q) = Reactant.@allowscalar(stackit(masses(AnyGamma, q[1], q[2])))
l(q) = sum(w .* f(q))
rp = Reactant.to_rarray(p)
println("host max err:     ", maximum(abs, masses(AnyGamma, p...) .- masses(Gamma, p...)))
println("Reactant max err: ", maximum(abs, Array(@jit f(rp)) .- masses(Gamma, p...)))
println("Reactant gradient: ", Array(@jit(Enzyme.gradient(Reverse, l, rp))[1]))
println("Enzyme, Gamma:     ", Enzyme.gradient(set_runtime_activity(Reverse),
    q -> sum(w .* masses(Gamma, q[1], q[2])), p)[1])
grid(lo, hi, n) = exp.(range(log(lo), log(hi); length = n))
errs = [(maximum(abs, masses(AnyGamma, k, θ) .- masses(Gamma, k, θ)), k, inv(θ))
    for k in grid(0.1, 50.0, 25), θ in inv.(grid(0.01, 20.0, 25))]
println("grid, shape 0.1 to 50, rate 0.01 to 20, worst (err, shape, rate): ",
    maximum(errs))
