# Plot time against strata from every results-*.csv here into figure.png.
using CSV, DataFrames, CairoMakie

files = filter(f -> startswith(f, "results-") && endswith(f, ".csv"),
    readdir(@__DIR__))
df = reduce(vcat, [CSV.read(joinpath(@__DIR__, f), DataFrame) for f in files])
df = filter(r -> r.task in ("forward", "gradient") && isfinite(r.seconds), df)
df.backend = replace(df.backend, "Julia" => "Plain Julia")
label(r) = (r.machine == "mac" ? "Mac" : r.machine) * " " *
    (r.device == "gpu" ? "GPU (Float32)" : "CPU")
df.run = label.(eachrow(df))

colours = Dict(
    "Plain Julia" => "#1d2733", "Mooncake" => "#1f6f8b",
    "Enzyme" => "#b5432f", "Reactant" => "#4a5899",
)
runs = sort(unique(df.run); by = r -> (!startswith(r, "Mac"), r))
styles = Dict(zip(runs, [:solid, :dash, :dot][1:length(runs)]))

set_theme!(
    fontsize = 13, backgroundcolor = "#fbfaf7",
    Axis = (
        backgroundcolor = "#fbfaf7", xgridvisible = false,
        ygridcolor = (:black, 0.06), topspinevisible = false,
        rightspinevisible = false, xscale = log10, yscale = log10,
        xticks = (10.0 .^ (0:5), ["1", "10", "100", "1k", "10k", "100k"]),
        yticks = (10.0 .^ (-5:1), ["10 µs", "100 µs", "1 ms", "10 ms",
            "100 ms", "1 s", "10 s"]),
    ),
)
fig = Figure(size = (800, 400))
for (i, task) in enumerate(["forward", "gradient"])
    ax = Axis(fig[1, i]; title = task == "forward" ? "Log likelihood" :
        "Gradient", xlabel = "Strata (150 days each)",
        ylabel = i == 1 ? "Time" : "")
    for g in groupby(sort(filter(r -> r.task == task, df), :strata),
            [:backend, :run])
        b, run = g.backend[1], g.run[1]
        scatterlines!(ax, g.strata, g.seconds; color = colours[b],
            linestyle = styles[run], markersize = 5)
    end
    i == 2 && linkyaxes!(fig.content[1], ax)
end
backends = filter(b -> b in df.backend, ["Plain Julia", "Mooncake", "Enzyme",
    "Reactant"])
Legend(fig[1, 3],
    [
        [LineElement(color = colours[b]) for b in backends],
        [LineElement(color = "#8a8f98", linestyle = styles[r]) for r in runs],
    ],
    [backends, runs], ["Backend", "Device"]; framevisible = false,
    labelsize = 12, titlesize = 12)
save(joinpath(@__DIR__, "figure.png"), fig; px_per_unit = 2)
