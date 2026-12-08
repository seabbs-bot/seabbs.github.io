using ComposableRecurrences
using ComposableRecurrences: Depletion, Primary, contributions

# Fixed parts of a model of S strata over T days, with reports up to D days late.
function model(S, T; D = 14)
    gi = [0.05, 0.2, 0.3, 0.25, 0.12, 0.08]
    short = [0.25, 0.35, 0.2, 0.12, 0.05, 0.03]
    G = reduce(hcat, (t <= T ÷ 2 ? gi : short for t in 1:T))
    K = [0.9 * (i == j) + 0.1 / S for i in 1:S, j in 1:S]
    pop = fill(1.0e5, S)
    renewal = Recurrence(
        TimeVarying(G); coupling = K, modifiers = (Depletion(PerStratum(pop)),)
    )
    w = [d * exp(-d / 2) + 0.02 for d in 0:D]
    delay = Convolution(w ./ sum(w))
    return (; renewal, delay, z0 = fill(0.3, S, 1), seed = fill(10.0, S, 6),
        ρ = 0.3)
end

# Expected reports by stratum, delay and reference day, up to day `stop`.
function expected_triangle(θ, m; stop)
    z = Recurrence(θ.φ)(; history = m.z0, add = θ.ϵ)
    infections = m.renewal(exp.(z); history = m.seed)
    return contributions(
        m.delay, infections; gain = m.ρ, indexing = Primary(), stop
    )
end

# Poisson log likelihood of the reports seen by the last day, up to a constant.
# Cells reported later have n = μ = 0; adding iszero(n) keeps their log finite.
function loglik(θ, m, n)
    μ = expected_triangle(θ, m; stop = size(n, 3))
    return sum(n .* log.(μ .+ iszero.(n)) .- μ)
end
