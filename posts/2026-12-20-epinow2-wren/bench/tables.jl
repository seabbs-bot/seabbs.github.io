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

stan = read_csv("epinow2", "results", "timing.csv")
fits = [
    ("EpiNow2", "CPU", stan),
    ("Wren", "CPU", read_csv("results-wren", "timing-cpu-enzyme.csv")),
    ("Wren, Reactant", "CPU", read_csv("results-wren", "timing-cpu-reactant.csv")),
    ("Wren, Reactant", "GPU", read_csv("results-wren", "timing-gpu-reactant.csv")),
]
rows = map(fits) do (name, device, t)
    isnothing(t) && return [name, device, "not yet run", dash]
    [name, device, seconds(t.wall_time_s[1]), rate(t.ess_per_s_R_wall[1])]
end
write_table("runtime", ["Fit", "Device", "Fit time", "ESS per second"],
    rows; align = [":---", ":---", "---:", "---:"])

# == Many locations ==

multi_rows = Vector{Vector{String}}()
for file in sort(filter(f -> startswith(f, "timing-S"),
        readdir(here("results-multi"))))
    t = read_csv("results-multi", file)
    run = replace(file, "timing-" => "", ".csv" => "")
    d = read_csv("results-multi", "diagnostics-$run.csv")
    S = t.locations[1]
    push!(multi_rows, [string(S), uppercase(t.device[1]),
        seconds(t.wall_time_s[1]), rate(t.ess_per_s_all_wall[1])])
end
write_table("multi-fit",
    ["Locations", "Device", "Fit time", "ESS per second"],
    multi_rows; align = ["---:", ":---", "---:", "---:"])

# == Swapping the reproduction number model ==

function swap_row(process, tool, t)
    isnothing(t) && return [process, tool, "not yet run", dash]
    return [process, tool, seconds(t.wall_time_s[1]),
        rate(t.ess_per_s_R_wall[1])]
end
swaps = [
    ("Gaussian process", "EpiNow2", ("epinow2", "results", "timing.csv")),
    ("Gaussian process", "Wren", ("results-wren", "timing-cpu-enzyme.csv")),
    ("Daily random walk", "EpiNow2", ("epinow2", "results-rw1", "timing.csv")),
    ("Daily random walk", "Wren", ("results-rw1", "timing-cpu-enzyme.csv")),
    ("Weekly random walk", "EpiNow2", ("epinow2", "results-rw7", "timing.csv")),
    ("Weekly random walk", "Wren", ("results-rw7", "timing-cpu-enzyme.csv")),
]
write_table("rt-swap",
    ["Rt model", "Fit", "Fit time", "ESS per second"],
    [swap_row(p, tool, read_csv(f...)) for (p, tool, f) in swaps];
    align = [":---", ":---", "---:", "---:"])

