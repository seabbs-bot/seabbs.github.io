# A log normal that takes any number type, with the two methods
# ConvolvedDistributions asks for, so CensoredDistributions uses its closed
# form and Reactant can trace the delay.
using CensoredDistributions, ConvolvedDistributions, Distributions, Reactant
using Enzyme, SpecialFunctions
using ComposableRecurrences: delay_masses
Reactant.set_default_backend("cpu")
const CvD = ConvolvedDistributions
struct AnyLogNormal{T} <: ContinuousUnivariateDistribution; μ::T; σ::T; end
phi(z) = erfc(-z / sqrt(2.0)) / 2
Distributions.cdf(d::AnyLogNormal, x::Real) =
    x > 0 ? phi((log(x) - d.μ) / d.σ) : zero(d.μ)
Distributions.params(d::AnyLogNormal) = (d.μ, d.σ)
Distributions.partype(::AnyLogNormal{T}) where {T} = T
Base.minimum(::AnyLogNormal) = 0.0
Base.maximum(::AnyLogNormal) = Inf
function CvD.partial_expectation(d::AnyLogNormal)
    shifted = AnyLogNormal(d.μ + d.σ^2, d.σ)
    m = exp(d.μ + d.σ^2 / 2)
    return t -> m * cdf(shifted, t)
end
CvD.convolved_cdf(::CvD.Convolved, c::Tuple{Uniform, AnyLogNormal}, x::Real,
    ::AnalyticalSolver) =
    CvD.uniform_window_cdf(c[2], c[1], x, CvD.partial_expectation(c[2]))
masses(D, p) = delay_masses(double_interval_censored(D(p[1], p[2]),
    Uniform(0.0, 1.0); interval = 1.0), 15)
p = [1.6, 0.5]; w = collect(1.0:15.0)
ref = masses(LogNormal, p)
println("host, max err vs LogNormal: ", maximum(abs, masses(AnyLogNormal, p) .- ref))
rp = Reactant.to_rarray(p)
short(e) = first(sprint(showerror, e), 300)
where_(bt) = join([string(s.func, " ", basename(string(s.file)), ":", s.line) for s in stacktrace(bt)][1:min(end, 9)], " < ")
stackit(v) = reduce(vcat, [Reactant.broadcast_to_size(x, (1,)) for x in v])
f(q) = Reactant.@allowscalar(stackit(masses(AnyLogNormal, (q[1], q[2]))))
l(q) = sum(w .* f(q))
try
    v = Array(@jit f(rp)); println("Reactant value, max err: ", maximum(abs, v .- ref))
catch e; println("value: ", short(e), "\n ", where_(catch_backtrace())); end
try
    G = Array(@jit(Enzyme.gradient(Reverse, l, rp))[1])
    R = Enzyme.gradient(set_runtime_activity(Reverse), q -> sum(w .* masses(LogNormal, q)), p)[1]
    println("Reactant gradient ", G, "\nEnzyme, LogNormal ", R)
catch e; println("grad: ", short(e), "\n ", where_(catch_backtrace())); end
