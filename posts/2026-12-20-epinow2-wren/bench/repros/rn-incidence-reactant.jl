# ReproductionNumber: `Incidence(masses)` does not trace under Reactant, as
# `_gt_recurrence(masses::AbstractVector{<:Real}; ...)` in `max_delay.jl`
# rejects a traced vector: Reactant's numbers are not `Real`. The same
# renewal built with ComposableRecurrences traces.
# ReproductionNumber ac55f30, ComposableRecurrences bddaf30.
using ComposableRecurrences, Reactant
using ReproductionNumber: Incidence, reproduction_number
Reactant.set_default_backend("cpu")
g, R, h = [0.2, 0.5, 0.3], fill(1.5, 1, 10), fill(10.0, 1, 3)
rn(g, R, h) = sum(reproduction_number(Incidence(g), R; history = h))
cr(g, R, h) = sum(Recurrence(g)(R; history = h))
println("plain: ", rn(g, R, h) == cr(g, R, h))
for (name, f) in ("Recurrence" => cr, "Incidence" => rn)
    r = try
        string(Float64(Reactant.@jit f(Reactant.to_rarray(g),
            Reactant.to_rarray(R), Reactant.to_rarray(h))))
    catch e
        first(split(sprint(showerror, e), "\n"))
    end
    println(rpad(name, 12), r)
end
