# forward.png, gradient.png and ratio.png from the results-mac-*.csv files.
using CSV, DataFrames
include(joinpath(@__DIR__, "theme.jl"))

const grey = colorant"#8a8f98"
const CHIP = "Apple M4 Max"
read_runs(d) = CSV.read(joinpath(@__DIR__, "results-mac-$d.csv"), DataFrame)
df = reduce(vcat, read_runs.(["cpu64", "cpu32", "metal"]))
df = filter(r -> isfinite(r.seconds), df)

const DEVICES = Dict(
    "cpu64" => "CPU, Float64", "cpu32" => "CPU, Float32",
    "metal" => "GPU (Metal), Float32",
)
const STRATA_TICKS =
    ([1, 10, 100, 1000, 3000], ["1", "10", "100", "1k", "3k"])
const TIME_TICKS = (10.0 .^ (-5:1),
    ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s"])

function axis(where; ylabel, yticks = TIME_TICKS)
    return Axis(where; xscale = log10, yscale = log10, ylabel, yticks,
        xlabel = "Strata (100 days each, $CHIP)", xticks = STRATA_TICKS)
end

# One line per series, with a label at its last point if given.
function series!(ax, x, y, label = nothing; color, linestyle = :solid)
    scatterlines!(ax, x, y; color, linestyle, linewidth = 2, markersize = 8,
        strokecolor = paper, strokewidth = 1.5)
    label === nothing && return nothing
    text!(ax, last(x), last(y); text = "  " * label, color,
        align = (:left, :center), fontsize = 12)
    return nothing
end

# A legend of backends by colour and precision by line style.
const BACKENDS = [("Mooncake", teal), ("Enzyme", brick)]
const PRECISIONS = [("cpu64", :solid), ("cpu32", :dash)]
function backend_legend(where)
    elements = vcat(
        [LineElement(; color, linewidth = 2) for (_, color) in BACKENDS],
        [LineElement(; color = grey, linestyle, linewidth = 2)
            for (_, linestyle) in PRECISIONS],
    )
    labels = vcat(first.(BACKENDS), ["CPU, Float64", "CPU, Float32"])
    return Legend(where, elements, labels; orientation = :horizontal,
        framevisible = false, halign = :left, tellwidth = false)
end

pick(backend, device) = sort(filter(r -> r.backend == backend &&
    r.device == device, df), :strata)
save_fig(fig, name) = save(joinpath(@__DIR__, name), fig; px_per_unit = 2)

# Forward run time by device.
fig = Figure(size = (800, 400))
ax = axis(fig[1, 1]; ylabel = "Time of one log likelihood")
for (device, color) in [("cpu64", ink), ("cpu32", slate), ("metal", teal)]
    g = pick("Plain Julia", device)
    series!(ax, g.strata, g.seconds, DEVICES[device]; color)
end
xlims!(ax, 0.7, 6.0e4)
save_fig(fig, "forward.png")

# Gradient time by backend and precision.
fig = Figure(size = (800, 400))
ax = axis(fig[1, 1]; ylabel = "Time of one gradient")
for (backend, color) in BACKENDS, (device, linestyle) in PRECISIONS
    g = pick(backend, device)
    series!(ax, g.strata, g.seconds; color, linestyle)
end
backend_legend(fig[0, 1])
save_fig(fig, "gradient.png")

# Gradient time over forward time on the same device and precision.
fig = Figure(size = (800, 400))
ax = axis(fig[1, 1]; ylabel = "Gradient time / forward time",
    yticks = ([1, 1.5, 2, 3, 5], ["1", "1.5", "2", "3", "5"]))
hlines!(ax, 1; color = (grey, 0.6), linestyle = :dot)
for (backend, color) in BACKENDS, (device, linestyle) in PRECISIONS
    g = innerjoin(pick(backend, device), pick("Plain Julia", device);
        on = :strata, makeunique = true)
    series!(ax, g.strata, g.seconds ./ g.seconds_1; color, linestyle)
end
backend_legend(fig[0, 1])
save_fig(fig, "ratio.png")
