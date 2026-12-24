# Check the masses of Wren's delays (`wren-delays.jl`) against
# Distributions.jl's types, both censored by CensoredDistributions, over the
# priors' tails: the masses by day, that none is below zero by more than
# rounding, and the gradient of a weighted sum of them. Both ways of working
# them out are checked, Enzyme on the CPU and Reactant.
#
#   julia --project=. delay-grid.jl
#
# Writes `results-wren/delay-grid.csv`.
include(joinpath(@__DIR__, "model.jl"))
using CSV, DataFrames, Enzyme, ForwardDiff, Reactant
import Distributions
Reactant.set_default_backend("cpu")

grid(lo, hi, n) = exp.(range(log(lo), log(hi); length = n))
const lags = 15
weights = collect(1.0:lags)
families = (;
    gamma = (wren = Gamma,
        reference = Distributions.Gamma,
        a = grid(0.1, 60.0, 25), b = grid(0.05, 100.0, 25)),
    lognormal = (wren = LogNormal,
        reference = Distributions.LogNormal,
        a = range(-3.0, 5.0; length = 25), b = grid(0.05, 100.0, 25)))

masses(family::Type{F}, a, b) where {F} = delay_masses(family(a, b), lags)
weighted(family::Type{F}, a, b, w) where {F} =
    sum(w .* masses(family, a, b))
gradient(family::Type{F}, a, b, w) where {F} = Enzyme.gradient(Reverse,
    Const(weighted), Const(family), a, b, Const(w))[2:3]

rows = [begin
    x, y = ConcreteRNumber(1.0), ConcreteRNumber(2.0)
    w = Reactant.to_rarray(weights)
    rx_masses = @compile masses(wren, x, y)
    rx_gradient = @compile gradient(wren, x, y, w)
    [begin
        m = masses(reference, a, b)
        g = ForwardDiff.gradient(p -> weighted(reference, p..., weights),
            [a, b])
        ra, rb = ConcreteRNumber(a), ConcreteRNumber(b)
        ways = (
            enzyme = (masses(wren, a, b), gradient(wren, a, b, weights)),
            reactant = (Array(rx_masses(wren, ra, rb)),
                Float64.(rx_gradient(wren, ra, rb, w))))
        [(; name, backend, a, b, min_mass = minimum(x), sum = sum(x),
            max_error = maximum(abs.(x .- m)),
            gradient_error = maximum(abs.(dx .- g) ./ max.(1, abs.(g))))
            for (backend, (x, dx)) in pairs(ways)]
    end for a in as for b in bs]
end for (name, (wren, reference, as, bs)) in pairs(families)] |>
    Iterators.flatten |> Iterators.flatten |> DataFrame

show(combine(groupby(rows, [:name, :backend]), :min_mass => minimum,
    :sum => maximum, :max_error => maximum, :gradient_error => maximum);
    allcols = true)
println()
mkpath(joinpath(@__DIR__, "results-wren"))
CSV.write(joinpath(@__DIR__, "results-wren", "delay-grid.csv"), rows)
# ConvolvedDistributions' gamma is approximate by design. It aims for a
# relative error of 1e-6 in a value and 1e-4 in a gradient, and is closer than
# that here. On the CPU both sides use it, so only Reactant's differ.
tolerance = 1e-8
@assert maximum(rows.max_error) < tolerance
@assert minimum(rows.min_mass) >= 0
@assert maximum(rows.sum) <= 1 + tolerance
@assert maximum(rows.gradient_error) < 1e-5
