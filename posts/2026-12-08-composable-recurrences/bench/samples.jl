include("example.jl")
include("theme.jl")
using Random, Distributions

# One draw from the model for four strata over 100 days.
strata, days = 4, 100
nowcast = model(strata, days)
rng = Xoshiro(3)
params = (; ϵ = 0.06 .* randn(rng, strata, days), φ = [0.9])

# What it implies for the reproduction number, infections and reports.
R = exp.(Recurrence(params.φ)(; history = nowcast.z0, add = params.ϵ))
infections = nowcast.renewal(R; history = nowcast.seed)
# After depletion: infections over the pressure from earlier infections.
pressure = ComposableRecurrences.pressure(
    nowcast.renewal, infections; history = nowcast.seed
)
R_depleted = infections ./ pressure
max_delay = 14
triangle = rand.(rng, Poisson.(
    expected_triangle(params, nowcast; stop = days + max_delay)
))
final = dropdims(sum(triangle; dims = 2); dims = 2)[:, 1:days]
seen = [
    sum(triangle[i, d + 1, t] for d in 0:max_delay if t + d <= days)
        for i in 1:strata, t in 1:days
]

# One column for each stratum.
fig = Figure(size = (900, 560))
for i in 1:strata
    top = Axis(fig[1, i]; title = "Stratum $i", xticklabelsvisible = false)
    lines!(top, R[i, :]; color = (slate, 0.45), linewidth = 2,
        label = "Instantaneous")
    lines!(top, R_depleted[i, :]; color = slate, linewidth = 2,
        label = "Effective (adjusted for depletion)")
    hlines!(top, 1; color = (ink, 0.3), linestyle = :dash)
    middle = Axis(fig[2, i]; xticklabelsvisible = false)
    lines!(middle, infections[i, :]; color = brick, linewidth = 2)
    bottom = Axis(fig[3, i]; xlabel = "Day")
    lines!(bottom, final[i, :]; color = (ink, 0.45), linewidth = 2,
        label = "Final reports")
    lines!(bottom, seen[i, :]; color = teal, linewidth = 2,
        label = "Reported by day $days")
    vlines!(bottom, days; color = (ink, 0.5), linestyle = :dash)
    linkxaxes!(top, middle, bottom)
end
for (row, name) in enumerate(["Reproduction number", "Infections", "Reports"])
    Label(fig[row, 0], name; rotation = pi / 2, tellheight = false)
end
Legend(fig[4, 1:2], content(fig[1, 1]); orientation = :horizontal,
    framevisible = false)
Legend(fig[4, 3:4], content(fig[3, 1]); orientation = :horizontal,
    framevisible = false)
save(joinpath(@__DIR__, "..", "samples.png"), fig; px_per_unit = 2)
