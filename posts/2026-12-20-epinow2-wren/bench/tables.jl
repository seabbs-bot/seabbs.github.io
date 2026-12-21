# Write the post's runtime tables as Markdown from the results files, so the
# numbers in the post always match them. Run from bench/:
#   julia --project=. tables.jl
# Tables go to ../_tables/, which Quarto skips as pages; the post includes
# them with {{< include _tables/NAME.md >}}.
using CSV, DataFrames, Printf, Statistics

here(parts...) = joinpath(@__DIR__, parts...)
out(parts...) = joinpath(@__DIR__, "..", "_tables", parts...)
mkpath(out())

read_csv(parts...) = isfile(here(parts...)) ? CSV.read(here(parts...), DataFrame) :
    nothing

function write_table(name, header, rows; align = nothing)
    align = something(align, fill("---", length(header)))
    lines = ["| " * join(header, " | ") * " |", "|" * join(align, "|") * "|"]
    append!(lines, ["| " * join(r, " | ") * " |" for r in rows])
    write(out("$name.md"), join(lines, "\n") * "\n")
    println("Wrote _tables/$name.md")
end

dash = "–"
fmt(x, digits) = ismissing(x) || isnothing(x) ? dash : string(round(x; digits))
function μs(x)
    isnothing(x) && return dash
    x < 1000 ? @sprintf("%.0f µs", x) : @sprintf("%.1f ms", x / 1000)
end
seconds(x) = isnothing(x) ? dash : x < 120 ? @sprintf("%.0f s", x) :
    x < 7200 ? @sprintf("%.0f min", x / 60) : @sprintf("%.1f h", x / 3600)
# Two significant figures below 1, one decimal place above.
rate(x) = x < 1 ? @sprintf("%.2g", x) : @sprintf("%.1f", x)

# == Single location ==

bench_cpu = read_csv("results-wren", "bench-cpu.csv")
bench_gpu = read_csv("results-wren", "bench-gpu-reactant.csv")
function gradient(bench, backend, delays)
    isnothing(bench) && return nothing
    row = filter(r -> r.backend == backend && r.delays == delays, bench)
    return nrow(row) == 0 ? nothing : row.lp_and_grad_us[1]
end

stan = read_csv("epinow2", "results", "timing.csv")
fits = [
    ("EpiNow2 (Stan)", "CPU", stan, nothing, nothing),
    ("Wren, Enzyme", "CPU", read_csv("results-wren", "timing-cpu-enzyme.csv"),
        gradient(bench_cpu, "enzyme", "CensoredDistributions"), nothing),
    ("Wren, Reactant", "CPU", read_csv("results-wren", "timing-cpu-reactant.csv"),
        gradient(bench_cpu, "reactant", "closed form"), nothing),
    ("Wren, Reactant", "GPU (RTX 2070)",
        read_csv("results-wren", "timing-gpu-reactant.csv"),
        gradient(bench_gpu, "reactant", "closed form"), nothing),
]
rows = map(fits) do (name, device, t, grad, _)
    if isnothing(t)
        return [name, device, μs(grad), dash, "not yet run", dash, dash]
    end
    compile = hasproperty(t, :compile_s) ? seconds(t.compile_s[1]) : dash
    [name, device, μs(grad), compile, seconds(t.wall_time_s[1]),
        @sprintf("%.0f", t.min_ess_bulk_R[1]),
        rate(t.ess_per_s_R_wall[1])]
end
write_table("runtime",
    ["Fit", "Device", "Gradient", "Compile", "Fit time", "Min ESS (Rt)",
        "ESS per second"],
    rows; align = [":---", ":---", "---:", "---:", "---:", "---:", "---:"])

# == Many locations ==

multi_rows = Vector{Vector{String}}()
for file in sort(filter(f -> startswith(f, "timing-S"),
        readdir(here("results-multi"))))
    t = read_csv("results-multi", file)
    run = replace(file, "timing-" => "", ".csv" => "")
    d = read_csv("results-multi", "diagnostics-$run.csv")
    S = t.locations[1]
    push!(multi_rows, [string(S), string(20S + 18),
        uppercasefirst(t.backend[1]) * ", " * uppercase(t.device[1]),
        seconds(t.wall_time_s[1]), @sprintf("%.0f", t.min_ess_bulk_all[1]),
        @sprintf("%.2f", t.ess_per_s_all_wall[1]),
        isnothing(d) ? dash : string(sum(d.divergences)),
        isnothing(d) ? dash : @sprintf("%.1f", mean(d.mean_tree_depth))])
end
write_table("multi-fit",
    ["Locations", "Parameters", "Fit", "Fit time", "Min ESS",
        "ESS per second", "Divergences", "Tree depth"],
    multi_rows; align = ["---:", "---:", ":---", "---:", "---:", "---:",
        "---:", "---:"])

# == Swapping the reproduction number model ==

function swap_row(process, tool, t)
    isnothing(t) && return [process, tool, "not yet run", dash, dash]
    return [process, tool, seconds(t.wall_time_s[1]),
        @sprintf("%.0f", t.min_ess_bulk_R[1]),
        rate(t.ess_per_s_R_wall[1])]
end
swaps = [
    ("Weekly random walk", "EpiNow2", ("epinow2", "results", "timing.csv")),
    ("Weekly random walk", "Wren", ("results-wren", "timing-cpu-enzyme.csv")),
    ("Daily random walk", "EpiNow2", ("epinow2", "results-rw1", "timing.csv")),
    ("Daily random walk", "Wren", ("results-rw1", "timing-cpu-enzyme.csv")),
    ("Gaussian process", "EpiNow2", ("epinow2", "results-gp", "timing.csv")),
    ("Gaussian process", "Wren", ("results-gp", "timing-cpu-enzyme.csv")),
]
write_table("rt-swap",
    ["Rt model", "Fit", "Fit time", "Min ESS (Rt)", "ESS per second"],
    [swap_row(p, tool, read_csv(f...)) for (p, tool, f) in swaps];
    align = [":---", ":---", "---:", "---:", "---:"])

# == Mass matrix ==
# EpiNow2 and Wren with a diagonal and a dense mass matrix. Stan's dense runs
# differ only in their seed; results-dense is the post's usual seed.

function metric_row(name, metric, delays, t)
    isnothing(t) && return [name, metric, delays, "not yet run", dash, dash]
    return [name, metric, delays, seconds(t.wall_time_s[1]),
        @sprintf("%.0f", t.min_ess_bulk_R[1]),
        rate(t.ess_per_s_R_wall[1])]
end
metric_runs = [
    ("EpiNow2 (Stan)", "Diagonal", "EpiNow2", ("epinow2", "results", "timing.csv")),
    ("EpiNow2 (Stan)", "Dense", "EpiNow2",
        ("epinow2", "results-dense", "timing.csv")),
    ("EpiNow2 (Stan), seed 2", "Dense", "EpiNow2",
        ("epinow2", "results-dense-s2", "timing.csv")),
    ("EpiNow2 (Stan), seed 3", "Dense", "EpiNow2",
        ("epinow2", "results-dense-s3", "timing.csv")),
    ("Wren, Enzyme", "Diagonal", "CensoredDistributions",
        ("results-wren", "timing-cpu-enzyme.csv")),
    ("Wren, Enzyme", "Diagonal", "Closed form",
        ("results-wren", "timing-cpu-enzyme-closed.csv")),
    ("Wren, Enzyme", "Dense", "CensoredDistributions",
        ("results-wren", "timing-cpu-enzyme-dense.csv")),
    ("Wren, Enzyme", "Dense", "Closed form",
        ("results-wren", "timing-cpu-enzyme-dense-closed.csv")),
]
write_table("metric",
    ["Fit", "Mass matrix", "Delays", "Fit time", "Min ESS (Rt)",
        "ESS per second"],
    [metric_row(n, m, d, read_csv(f...)) for (n, m, d, f) in metric_runs];
    align = [":---", ":---", ":---", "---:", "---:", "---:"])
