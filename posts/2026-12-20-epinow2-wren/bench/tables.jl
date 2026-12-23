# Write the post's runtime tables as Markdown from the results files, so the
# numbers in the post always match them. Run from bench/:
#   julia --project=. tables.jl
# Tables go to ../_tables/, which Quarto skips as pages; the post includes
# them with {{< include _tables/NAME.md >}}.
using CSV, DataFrames, Printf, Statistics

here(parts...) = joinpath(@__DIR__, parts...)
out(parts...) = joinpath(@__DIR__, "..", "_tables", parts...)
mkpath(out())

read_csv(parts...) = isfile(here(parts...)) ?
    CSV.read(here(parts...), DataFrame) : nothing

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
# Seconds, minutes or hours, as the median needs, for each of `x`.
function seconds(x)
    unit, digits, divisor = x[1] < 0.95 ? ("s", 2, 1) :
        x[1] < 120 ? ("s", 0, 1) :
        x[1] < 7200 ? ("min", 0, 60) : ("h", 1, 3600)
    return with_range(v -> Printf.format(Printf.Format("%.$(digits)f"),
        v / divisor), x) * " $unit"
end
# The median, then the range in brackets unless it rounds to one value.
function with_range(show, (middle, low, high))
    show(low) == show(high) && return show(middle)
    return "$(show(middle)) ($(show(low))–$(show(high)))"
end
# Two significant figures below 1, one decimal place above.
rate(x) = x < 1 ? @sprintf("%.2g", x) : @sprintf("%.1f", x)

# A fit's timings, the median and range of each column over its seeds. The first seed's
# file is as named and the others add `-s2`, `-s3` and so on, to the folder
# for EpiNow2 and to the file for Wren. Files with no `load` column are from
# before the final runs and are left out.
function timings(parts...)
    dir, file = joinpath(parts[1:(end - 1)]...), splitext(parts[end])[1]
    seeds = first(parts) == "epinow2" ?
        [("$dir$s", "$file.csv") for s in ["", "-s2", "-s3", "-s4"]] :
        [(dir, "$file$s.csv") for s in ["", "-s2", "-s3", "-s4"]]
    runs = filter(t -> !isnothing(t) && hasproperty(t, :load),
        [read_csv(f...) for f in seeds])
    isempty(runs) && return nothing
    function col(name)
        all(hasproperty.(runs, name)) || return nothing
        x = [t[1, name] for t in runs]
        return (median(x), extrema(x)...)
    end
    return (; fit = col(:wall_time_s), ess_R = col(:ess_per_s_R_wall))
end
# Fit time and effective samples per second, for a table row.
function cells(t)
    isnothing(t) && return ["not yet run", dash]
    return [seconds(t.fit), with_range(rate, t.ess_R)]
end
columns = ["Fit time", "ESS per second"]

# Each fit is in one table only, beside the text that discusses it.

# == Single location ==

write_table("runtime", ["Fit", columns...],
    [["EpiNow2", cells(timings("epinow2", "results", "timing.csv"))...],
        ["Wren", cells(timings("results-wren", "timing-cpu-enzyme.csv"))...]];
    align = [":---", "---:", "---:"])
write_table("runtime-reactant", ["Device", columns...],
    [[uppercase(d), cells(timings("results-wren", "timing-$d-reactant.csv"))...]
        for d in ["cpu", "gpu"]];
    align = [":---", "---:", "---:"])

# == Swapping the reproduction number model ==

swaps = [
    ("Daily random walk", "EpiNow2", ("epinow2", "results-rw1", "timing.csv")),
    ("Daily random walk", "Wren", ("results-rw1", "timing-cpu-enzyme.csv")),
    ("Weekly random walk", "EpiNow2", ("epinow2", "results-rw7", "timing.csv")),
    ("Weekly random walk", "Wren", ("results-rw7", "timing-cpu-enzyme.csv")),
]
write_table("rt-swap",
    ["Rt model", "Fit", columns...],
    [[p, tool, cells(timings(f...))...] for (p, tool, f) in swaps];
    align = [":---", ":---", "---:", "---:"])

