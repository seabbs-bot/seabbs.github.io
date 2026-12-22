# ComposableRecurrences: a renewal with a Depletion modifier needs Enzyme's
# runtime activity; the same renewal without it does not. CR dev at 27f1a77,
# Enzyme 0.13.220, Julia 1.13.5. (Wren then enables runtime activity for
# any model with a depleting renewal.)
using ComposableRecurrences, Enzyme
using ComposableRecurrences: Depletion
const g = let w = collect(1.0:14.0) .^ 2 .* exp.(-(1.0:14.0)); w ./ sum(w) end
const seed = fill(50.0, 1, 14)
const population = [6e7]
const R = fill(1.1, 1, 120)
f_plain(R) = sum(log.(Recurrence(g)(R; history = seed)))
function f_depletion(R)
    S0 = population .- vec(sum(seed; dims = 2))
    pool = Depletion(PerStratum(population), ComposableRecurrences.Hazard(false);
        pools = (S = PerStratum(S0),))
    return sum(log.(Recurrence(g; modifiers = (pool,))(R; history = seed)))
end
for f in (f_plain, f_depletion)
    r = try
        Enzyme.gradient(Reverse, f, R); "ok"
    catch e
        first(split(sprint(showerror, e), "\n"))
    end
    println(rpad(string(f), 12), r)
end
