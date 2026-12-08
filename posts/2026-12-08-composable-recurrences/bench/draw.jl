include("model.jl")
include("theme.jl")
using Random

# One draw from the model for four strata over 100 days.
strata, days = 4, 100
model = build_model(model_inputs(strata, days))
rng = Xoshiro(3)
params = (;
    innovations = 0.06 .* randn(rng, strata, days),
    ar_coefficient = 0.9, initial_log_R = fill(0.2, strata, 1),
)
run = run_model(params, model)

# The effective reproduction number after depletion (local infections
# over the pressure from earlier infections), and reports drawn from the
# expected reports.
from_earlier = pressure(model.renewal, run.infections; history = run.seed)
effective_R = (run.infections .- model.imports) ./ from_earlier
reports = rand.(rng, Poisson.(run.expected))

# One column for each stratum.
fig = Figure(size = (900, 600))
for i in 1:strata
    top = Axis(fig[1, i]; title = "Stratum $i", xticklabelsvisible = false)
    lines!(top, exp.(run.log_R[i, :]); color = (slate, 0.45), linewidth = 2,
        label = "Instantaneous")
    lines!(top, effective_R[i, :]; color = slate, linewidth = 2,
        label = "Effective (adjusted for depletion)")
    hlines!(top, 1; color = (ink, 0.3), linestyle = :dash)
    middle = Axis(fig[2, i]; xticklabelsvisible = false)
    lines!(middle, run.infections[i, :]; color = brick, linewidth = 2)
    bottom = Axis(fig[3, i]; xlabel = "Day")
    lines!(bottom, run.expected[i, :]; color = (ink, 0.45), linewidth = 2,
        label = "Expected reports")
    scatter!(bottom, reports[i, :]; color = teal, markersize = 5,
        label = "Reports")
    linkxaxes!(top, middle, bottom)
end
for (row, name) in enumerate(["Reproduction number", "Infections", "Reports"])
    Label(fig[row, 0], name; rotation = pi / 2, tellheight = false)
end
Legend(fig[4, 1:2], content(fig[1, 1]); orientation = :horizontal,
    framevisible = false)
Legend(fig[4, 3:4], content(fig[3, 1]); orientation = :horizontal,
    framevisible = false)
save(joinpath(@__DIR__, "..", "draw.png"), fig; px_per_unit = 2)
