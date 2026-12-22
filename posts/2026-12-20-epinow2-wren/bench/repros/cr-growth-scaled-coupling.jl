using ComposableRecurrences
using LinearAlgebra: I
const CR = ComposableRecurrences
g = [0.1, 0.3, 0.3, 0.2, 0.1]
for (n, k) in (("vector kernel", g), ("PerStratum kernel", PerStratum(reshape(g, 1, :)))), c in (I, 2.0I)
    r = Recurrence(k; coupling = c); rate = only(CR.growth(r, PerStratum([1.5])).rate)
    h = CR.exponential_history([10.0], [rate], 5); y = r(PerStratum([1.5]); history = h, stop = 2)
    println(rpad(n, 18), " coupling ", c.λ, "  growth ", round(rate; digits = 4), "  actual ", round(log(y[2] / y[1]); digits = 4))
end
