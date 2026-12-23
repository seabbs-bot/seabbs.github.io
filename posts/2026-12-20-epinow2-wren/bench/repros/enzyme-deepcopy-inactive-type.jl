# Enzyme cannot compile `deepcopy` of a type that holds one marked with
# `EnzymeRules.inactive_type`: "BoundsError: attempt to access Bool at index
# [2]" from `aug_fwd_mi`. ComposableTimeSeries c81b3d7 marks the basis of an
# `HSGP` this way, and Wren (PR #458 head, 9531f23) deep copies model
# arguments under Enzyme, so a model that takes an `HSGP` as an argument
# fails. CTS 26d5332, whose block holds no array, works.
using Enzyme
mutable struct Basis
    const values::Matrix{Float64}
end
struct Block
    L::Float64
    basis::Basis
end
# Run with the argument `marked` to mark the type.
const MARKED = "marked" in ARGS
MARKED && (Enzyme.EnzymeRules.inactive_type(::Type{Basis}) = true)
f(x, b) = sum(x' * b.basis.values) * b.L
g(x, b) = f(x, deepcopy(b))
x, b = ones(2), Block(1.0, Basis(ones(2, 3)))
report(label, f) = println(label, ": ", try
    Enzyme.gradient(Reverse, f, x, Const(b))[1]
catch e
    first(sprint(showerror, e), 120)
end)
report("no deepcopy, marked = $MARKED", f)
report("deepcopy, marked = $MARKED", g)
