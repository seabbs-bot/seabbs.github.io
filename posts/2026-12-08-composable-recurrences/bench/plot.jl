# Plot time against strata from every results-*.csv here into figure.png.
using CSV, DataFrames, CairoMakie

files = filter(f -> startswith(f, "results-") && endswith(f, ".csv"),
    readdir(@__DIR__))
df = reduce(vcat, [CSV.read(joinpath(@__DIR__, f), DataFrame) for f in files])
df = filter(r -> r.task in ("forward", "gradient") && isfinite(r.seconds), df)
label(r) = (r.machine == "mac" ? "Mac" : r.machine) * " " * uppercase(r.device)
df.run = label.(eachrow(df))

colours = Dict(
    "Julia" => "#1d2733", "Mooncake" => "#1f6f8b",
    "Enzyme" => "#b5432f", "Reactant" => "#4a5899",
)
runs = sort(unique(df.run))
styles = Dict(zip(runs, [:solid, :dash, :dot][1:length(runs)]))

set_theme!(
    fontsize = 13, backgroundcolor = "#fbfaf7",
    Axis = (
        backgroundcolor = "#fbfaf7", xgridvisible = false,
        ygridcolor = (:black, 0.06), topspinevisible = false,
        rightspinevisible = false, xscale = log10, yscale = log10,
    ),
)
fig = Figure(size = (800, 400))
for (i, task) in enumerate(["forward", "gradient"])
    ax = Axis(fig[1, i]; title = task == "forward" ? "Log likelihood" :
        "Gradient", xlabel = "Strata (150 days each)",
        ylabel = i == 1 ? "Seconds" : "")
    for g in groupby(sort(filter(r -> r.task == task, df), :strata),
            [:backend, :run])
        b, run = g.backend[1], g.run[1]
        scatterlines!(ax, g.strata, g.seconds; color = colours[b],
            linestyle = styles[run], markersize = 5)
    end
    i == 2 && linkyaxes!(fig.content[1], ax)
end
backends = filter(b -> b in df.backend, ["Julia", "Mooncake", "Enzyme",
    "Reactant"])
Legend(fig[1, 3],
    [
        [LineElement(color = colours[b]) for b in backends],
        [LineElement(color = "#8a8f98", linestyle = styles[r]) for r in runs],
    ],
    [backends, runs], ["Backend", "Device"]; framevisible = false,
    labelsize = 12, titlesize = 12)
save(joinpath(@__DIR__, "figure.png"), fig; px_per_unit = 2)
