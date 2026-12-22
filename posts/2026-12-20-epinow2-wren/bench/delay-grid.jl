# Check the closed-form delays over the priors' tails: every mass is at least
# zero and each set sums to at most one, P(a, x) matches SpecialFunctions,
# the array form Reactant traces matches the CPU's, and the masses match
# CensoredDistributions where both apply.
#
#   julia --project=. delay-grid.jl
#
# Writes `results-wren/delay-grid.csv`.
include(joinpath(@__DIR__, "model.jl"))
using CSV, DataFrames
using SpecialFunctions: gamma_inc, loggamma
import CensoredDistributions, Distributions

grid(lo, hi, n) = exp.(range(log(lo), log(hi); length = n))
lags = 15

# P(a, x) against SpecialFunctions, over shapes and the x the lags reach.
p_err = maximum(Iterators.product(grid(0.1, 100.0, 40),
        grid(1e-3, 2000.0, 80))) do (a, x)
    w = exp(a * log(x) - x - loggamma(a + 1))
    P = x < a + 1 ? w * gamma_series(a, x) : 1 - w * gamma_fraction(a, x)
    Q = 1 - P
    p, q = gamma_inc(a, x)
    max(abs(P - p), abs(Q - q))
end

# The method Reactant traces, which works on whole arrays, on plain numbers.
censored_masses_arrays(d, lags) =
    invoke(censored_masses, Tuple{Any, Any}, d, lags)
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
reference(d::CensoredGamma) = Distributions.Gamma(d.shape, d.scale)
reference(d::CensoredLogNormal) = Distributions.LogNormal(d.μ, d.σ)

function check(family, d)
    m = censored_masses(d, lags)
    traced = censored_masses_arrays(d, lags)
    cd = delay_masses(reference(d), lags)
    return (; family, a = getfield(d, 1), b = getfield(d, 2),
        min_mass = minimum(m), sum = sum(m),
        array_vs_scalar = maximum(abs.(traced .- m)),
        vs_censoreddistributions = maximum(abs.(m .- cd)))
end

rows = vcat(
    [check("gamma", censored_gamma_by_rate(k, r))
        for k in grid(0.1, 50.0, 25), r in grid(0.01, 20.0, 25)],
    [check("lognormal", censored_lognormal(μ, σ))
        for μ in range(-3.0, 5.0; length = 25), σ in grid(0.05, 3.0, 25)],
) |> vec |> DataFrame

println("P and Q vs SpecialFunctions.gamma_inc: max abs error ", p_err)
summary = combine(groupby(rows, :family),
    :min_mass => minimum, :sum => maximum,
    :array_vs_scalar => maximum, :vs_censoreddistributions => maximum)
show(summary; allcols = true)
println()
mkpath(joinpath(@__DIR__, "results-wren"))
CSV.write(joinpath(@__DIR__, "results-wren", "delay-grid.csv"), rows)
@assert p_err < 1e-12
@assert minimum(rows.min_mass) >= 0
@assert maximum(rows.sum) <= 1 + 1e-12
