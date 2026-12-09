# ../benchmarks.png from the MacBook Pro and RTX 2070 timings.
using AlgebraOfGraphics, CSV, DataFrames, Printf
include(joinpath(@__DIR__, "theme.jl"))

function read_run(tag)
    results = CSV.read(joinpath(@__DIR__, "results-$tag.csv"), DataFrame)
    replace!(results.backend, "Hand-written" => "Robot-written",
        "Enzyme on hand-written" => "Enzyme on robot-written")
    return filter(r -> isfinite(r.seconds), results)
end

function cpu_series(tag, color, style)
    versions = read(joinpath(@__DIR__, "versions-$tag.txt"), String)
    threads = match(r"^julia: \S+\s+threads: (\d+)\s+BLAS threads: (\d+)"m, versions)
    julia, blas = threads.captures
    return (tag, "Package", "CPU · $julia Julia / $blas BLAS", color, style)
end

# Each series gives the results file suffix, backend, label, colour and style.
const CPU_FORWARD = [
    cpu_series("mac-cpu32", muted, :dash),
    cpu_series("mac-cpu32-threaded", ink, :solid),
    cpu_series("mac-cpu32-blas4", brick, :dash),
    cpu_series("mac-cpu32-threaded-blas4", ochre, :dot),
    ("mac-cpu", "Reactant", "Reactant · Float64", slate, :solid),
    ("mac-cpu", "Robot-written", "Robot-written loop · Float64", teal, :dashdot),
]
const GPU_FORWARD = [
    ("mac-metal", "Package", "M4 Max · Metal", teal, :solid),
]
const CPU_GRADIENTS = [
    ("mac-cpu", "Mooncake", "Mooncake", teal, :solid),
    ("mac-cpu", "Enzyme", "Enzyme", brick, :solid),
    ("mac-cpu", "Reactant", "Reactant", slate, :solid),
    ("mac-cpu", "Robot-written", "Robot-written gradient", muted, :dash),
    ("mac-cpu", "Enzyme on robot-written", "Enzyme on plain loop", ochre, :dashdot),
]
const CUDA_GRADIENTS = [
    ("gpu-cuda", "Mooncake", "Mooncake", teal, :solid),
    ("gpu-cuda", "Enzyme", "Enzyme", brick, :solid),
    ("gpu-cuda", "Reactant", "Reactant", slate, :solid),
]

has_cuda = isfile(joinpath(@__DIR__, "results-gpu-cuda.csv"))
if has_cuda
    append!(GPU_FORWARD, [
        ("gpu-cuda", "Package", "RTX 2070 · CUDA", ink, :dash),
        ("gpu-cuda", "Reactant", "RTX 2070 · Reactant", slate, :solid),
    ])
end
panels = [
    ("forward", "M4 Max CPU log likelihood", CPU_FORWARD),
    ("forward", "GPU log likelihood · Float32", GPU_FORWARD),
    ("gradient", "M4 Max CPU gradient · Float64", CPU_GRADIENTS),
    ("gradient", "RTX 2070 GPU gradient · Float32", has_cuda ? CUDA_GRADIENTS : empty(CUDA_GRADIENTS)),
]

tags = unique([line[1] for (_, _, lines) in panels for line in lines])
runs = Dict(tag => read_run(tag) for tag in tags)
function draw_timings(panels, runs; relative = false, by_days = false)
    x = by_days ? :days : :strata
    xlabel = by_days ? "Days (1,000 strata)" : "Strata (100 days each)"
    xticks = by_days ? [100, 200, 400] :
        ([1, 10, 100, 1000, 3000, 10000], ["1", "10", "100", "1k", "3k", "10k"])
    ylabel = relative ? "Relative time" : "Time per call"
    yticks = relative ?
        (10.0 .^ (-3:4), ["0.001×", "0.01×", "0.1×", "1×", "10×", "100×", "1,000×", "10,000×"]) :
        (10.0 .^ (-5:2), ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"])
    cpu_relative_ticks = ([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10],
        ["0.05×", "0.1×", "0.2×", "0.5×", "1×", "2×", "5×", "10×"])
    fig = Figure(size = (1000, 740))
    axes = Axis[]
    for (k, (task, title, candidates)) in enumerate(panels)
        lines = filter(line -> haskey(runs, first(line)), candidates)
        isempty(lines) && continue
        series = vcat(map(lines) do (tag, backend, label, _, _)
            rows = filter(r -> r.backend == backend && r.task == task, runs[tag])
            select(sort(rows, x), x, :seconds, [] => ByRow(() -> label) => :series)
        end...)
        if relative
            baseline = filter(r -> r.backend == "Robot-written" && r.task == task, runs["mac-cpu"])
            baseline = select(baseline, :strata, :seconds => :baseline)
            series = sort!(innerjoin(series, baseline; on = :strata), [:series, :strata])
            series.seconds ./= series.baseline
        end
        isempty(series) && continue
        labels = [label for (_, _, label, _, _) in lines if label in series.series]
        colour = [label => color for (_, _, label, color, _) in lines]
        style = [label => linestyle for (_, _, label, _, linestyle) in lines]

        order = :series => ""
        spec = data(series) *
            mapping(x => xlabel, :seconds => ylabel;
                color = order, linestyle = order) *
            visual(ScatterLines; linewidth = 2, markersize = 7, strokecolor = paper, strokewidth = 1.2)
        if relative
            reference = data((; baseline = [1.0])) * mapping(:baseline => ylabel) *
                visual(HLines; color = muted, linestyle = :dash, linewidth = 1)
            spec = reference + spec
        end
        row = k <= 2 ? 1 : 3
        column = isodd(k) ? 1 : 2
        panel, guide = fig[row, column], fig[row + 1, column]
        drawn = draw!(panel, spec, scales(Color = (; palette = colour, categories = labels),
                LineStyle = (; palette = style, categories = labels));
            axis = (; title, titlealign = :left, titlesize = 20, titlefont = :regular,
                xscale = by_days ? log2 : log10, yscale = log10, ylabel, ylabelvisible = column == 1,
                xlabelsize = 17, ylabelsize = 17, xticklabelsize = 15, yticklabelsize = 15, xticks,
                yticks = relative && column == 1 ? cpu_relative_ticks : yticks))
        push!(axes, only(drawn).axis)
        AlgebraOfGraphics.legend!(guide, drawn; orientation = :horizontal, nbanks = column == 1 ? 3 : 2,
            framevisible = false, labelsize = 16, patchsize = (28, 13),
            tellwidth = false, halign = :center)
    end
    if relative
        linkxaxes!(axes...)
    else
        linkaxes!(axes...)
    end
    rowgap!(fig.layout, 2, 22)
    name = by_days ? "benchmarks-horizon" : relative ? "benchmarks-relative" : "benchmarks"
    save_figure(name, fig; png = !(by_days || relative))
end

draw_timings(panels, runs)
draw_timings(panels, runs; relative = true)

if isfile(joinpath(@__DIR__, "results-horizons.csv"))
    results = read_run("horizons")
    horizon_runs = Dict(rows.configuration[1] => rows for rows in groupby(results, :configuration))
    draw_timings(panels, horizon_runs; by_days = true)
end

function forward_seconds(tag, strata)
    row = only(filter(r -> r.backend == "Package" && r.task == "forward" &&
        r.strata == strata, runs[tag]))
    return row.seconds
end

milliseconds(seconds) = @sprintf("%g", round(1000 * seconds; sigdigits = 2))

if has_cuda
    tags = ("mac-cpu32-blas4", "mac-metal", "gpu-cuda")
    times_1000 = forward_seconds.(tags, 1000)
    times_3000 = forward_seconds.(tags, 3000)
    cpu_1000, metal_1000, cuda_1000 = milliseconds.(times_1000)
    cpu_3000, metal_3000, cuda_3000 = milliseconds.(times_3000)
    summary = "At 1,000 strata, the Mac CPU with one Julia thread and four BLAS threads took $cpu_1000 ms, compared with " *
        "$metal_1000 ms on Metal and $cuda_1000 ms on the RTX 2070."
    if all(times_3000 .> times_1000) &&
            first(times_1000) < min(times_1000[2:end]...) &&
            first(times_3000) > max(times_3000[2:end]...)
        summary *= " By 3,000 strata, all three runs took longer, but both GPUs had pulled ahead, " *
            "with Metal at $metal_3000 ms and the RTX 2070 at $cuda_3000 ms against $cpu_3000 ms on the CPU."
    else
        summary *= " At 3,000 strata, those times were $cpu_3000 ms, $metal_3000 ms and $cuda_3000 ms, respectively."
    end
    if all(tag -> any(r -> r.backend == "Package" && r.task == "forward" &&
            r.strata == 10_000, eachrow(runs[tag])), tags)
        times_10000 = forward_seconds.(tags, 10_000)
        cpu_10000, metal_10000, cuda_10000 = milliseconds.(times_10000)
        gpu_ratios_3000 = first(times_3000) ./ times_3000[2:end]
        gpu_ratios_10000 = first(times_10000) ./ times_10000[2:end]
        summary *= if all(gpu_ratios_3000 .> 1) && all(gpu_ratios_10000 .> gpu_ratios_3000)
            " At 10,000 strata, the lead grew, with $metal_10000 ms on Metal and $cuda_10000 ms on the RTX 2070 " *
                "against $cpu_10000 ms on the CPU."
        else
            " At 10,000 strata, the CPU took $cpu_10000 ms, Metal took $metal_10000 ms and the RTX 2070 took $cuda_10000 ms."
        end
    end
    write(joinpath(@__DIR__, "..", "_benchmark-summary.md"), summary * "\n")
end
