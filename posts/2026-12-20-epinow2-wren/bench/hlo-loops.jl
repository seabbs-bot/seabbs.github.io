# Count the loops Reactant compiles for the log density and its gradient,
# with the gamma delay written two ways.
#
#   julia --project=. hlo-loops.jl
#
# On a GPU every iteration of a compiled `while` loop costs a kernel launch
# and a check of its condition, a few microseconds each, so the number of
# iterations sets the floor of a call. The old gamma delay broadcasts Wren's
# scalar incomplete gamma, which runs a fixed 256-term series on traced
# numbers, over the lags; Reactant compiles that to a loop over the lags
# around a loop over the terms. The current one (`wren-delays.jl`)
# runs the series as array operations.
#
# Writes `results-wren/hlo-loops.csv`: StableHLO operations, `while` loops
# and their total iterations, each nested loop's trip count times those of
# the loops around it. Loops that can stop early, those of the growth rate's
# solve, are counted apart, with the most iterations they could run. They
# stop after a few.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
using DataFrames, Enzyme, Reactant
import WrenDists as WD
Reactant.set_default_backend("cpu")

# == The old gamma delay ==

struct OldCensoredGamma{T}
    shape::T
    scale::T
end
old_censored_gamma_by_rate(shape, rate) =
    OldCensoredGamma(promote(shape, inv(rate))...)
# Old: Wren's scalar incomplete gamma, broadcast over the lags.
old_regularised_gamma(a, x) = exp(WD.loggammap(a, x))
function ComposableRecurrences.delay_masses(d::OldCensoredGamma, lags;
        width = 1)
    t = collect(1.0:lags)
    x = t ./ d.scale
    G = t .* old_regularised_gamma.(d.shape, x) .-
        d.shape .* d.scale .* old_regularised_gamma.(d.shape .+ 1, x)
    F = G .- vcat(zero(eltype(G)), G[1:(end - 1)])
    return F .- vcat(zero(eltype(F)), F[1:(end - 1)])
end

# == Counting ==

# Integer constants, by name, in the StableHLO text.
function integer_constants(lines)
    c = Dict{String, Int}()
    for l in lines
        m = match(r"(%\S+) = stablehlo\.constant dense<(-?\d+)> : tensor<i64>",
            l)
        m === nothing || (c[m[1]] = parse(Int, m[2]))
    end
    return c
end

# The trip count of the loop opening on line `i`: its limit, from the first
# `compare LT` of the condition, less its counter's first value.
function trip_count(lines, i, constants)
    for l in lines[(i + 1):min(i + 8, end)]
        m = match(r"compare\s+LT, (%[\w#]+), (%[\w#]+)", l)
        m === nothing && continue
        # The counter's first value, from the loop's header.
        first_value = Dict(m.captures[1] => m.captures[2] for m in
            eachmatch(r"(%iterArg\w*) = (%[\w#]+)", lines[i]))
        start = get(constants, get(first_value, m[1], ""), 0)
        return constants[m[2]] - start
    end
    error("no loop limit after line $i")
end

# A loop that can stop early joins its limit to a second condition.
stops_early(lines, i) =
    any(contains("stablehlo.and "), lines[(i + 1):min(i + 8, end)])

function count_loops(hlo)
    lines = split(hlo, '\n')
    constants = integer_constants(lines)
    loops, iterations, early_loops, early_limit = 0, 0, 0, 0
    depth = 0
    # The depth each open loop closes at, its iterations and if it stops early.
    enclosing = Tuple{Int, Int, Bool}[]
    for (i, l) in enumerate(lines)
        if occursin("stablehlo.while(", l)
            _, outer, outer_early = isempty(enclosing) ? (0, 1, false) :
                last(enclosing)
            n = trip_count(lines, i, constants) * outer
            early = outer_early || stops_early(lines, i)
            if early
                early_loops += 1
                early_limit += n
            else
                loops += 1
                iterations += n
            end
            push!(enclosing, (depth, n, early))
        end
        depth += count('{', l) - count('}', l)
        while !isempty(enclosing) && depth <= first(last(enclosing)) &&
                !occursin("stablehlo.while(", l)
            pop!(enclosing)
        end
    end
    ops = length(collect(eachmatch(r"stablehlo\.[a-z_]+", hlo)))
    return (; operations = ops, while_loops = loops, iterations,
        early_loops, early_limit)
end

# Wren's compiled log density, and its value and gradient, at one point.
function stablehlo(model)
    vm = VecModel(model, AutoReactant(DEFAULT_AD))
    x = Reactant.to_rarray(vm.sample)
    ext = Base.get_extension(WrenCore, :WrenCoreReactantExt)
    grad = ext.ValueAndGradientCallable(vm.lp_func, vm.adtype)
    return (lp = string(Reactant.@code_hlo vm.lp_func(x)),
        lp_and_grad = string(Reactant.@code_hlo grad(x)))
end

delays = [
    "old: scalar series broadcast over lags" => old_censored_gamma_by_rate,
    "current: series as array operations" => gamma_delay,
]
rows = [begin
    data = epinow2_data()
    generation_time = merge(data.priors.generation_time, (; family = gamma))
    data = merge(data, (; priors = merge(data.priors, (; generation_time))))
    hlo = stablehlo(epinow2(data))
    [(; gamma_delay = name, call, count_loops(getproperty(hlo, call))...)
        for call in (:lp, :lp_and_grad)]
end for (name, gamma) in delays] |> Iterators.flatten |> DataFrame

CSV.write(joinpath(@__DIR__, "results-wren", "hlo-loops.csv"), rows)
show(rows; allcols = true)
println()
