# `growth` on a `PerStratum` matrix kernel infers as `Any` once Reactant is
# loaded, so Enzyme calls what follows dynamically and may need runtime
# activity. Run with and without the argument `reactant`.
"reactant" in ARGS && @eval using Reactant
using ComposableRecurrences, LinearAlgebra
using ComposableRecurrences: growth
rate_vector(g, R) = growth(Recurrence(g; coupling = I), PerStratum(R)).rate
rate_matrix(g, R) = growth(Recurrence(PerStratum(repeat(g', length(R)));
    coupling = I), PerStratum(R)).rate
args = (Vector{Float64}, Vector{Float64})
println("Reactant loaded: ", "reactant" in ARGS)
println("vector kernel:            ", Base.return_types(rate_vector, args))
println("PerStratum matrix kernel: ", Base.return_types(rate_matrix, args))
