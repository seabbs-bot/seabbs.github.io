# CR: `growth` with a vector kernel and a PerStratum gain of length one does
# not take the one-stratum route, which needs a PerStratum matrix kernel.
using ComposableRecurrences, Chairmarks
using LinearAlgebra: I
const CR = ComposableRecurrences
g = [0.1, 0.3, 0.3, 0.2, 0.1]; R = PerStratum([1.5])
r1 = Recurrence(g; coupling = I); r2 = Recurrence(PerStratum(reshape(g, 1, :)); coupling = I)
println(CR._one_stratum(r1.kernel, r1.coupling, R), " ", CR._one_stratum(r2.kernel, r2.coupling, R), " same rate ", CR.growth(r1, R).rate ≈ CR.growth(r2, R).rate)
display(@b CR.growth($r1, $R)); display(@b CR.growth($r2, $R))
