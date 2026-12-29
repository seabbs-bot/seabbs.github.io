# Figures for the post, in light (default) or dark (`--dark`) colours.
#
#   julia --project=. plot.jl
#   julia --project=. plot.jl --dark
#
# Each figure is skipped, with a message, if its inputs are missing.
using CSV, DataFrames, Dates
include(joinpath(@__DIR__, "theme.jl"))

path(parts...) = joinpath(@__DIR__, parts...)
read_csv(file) = CSV.read(file, DataFrame)

function inputs_present(name, files)
    missing_files = filter(!isfile, files)
    isempty(missing_files) && return true
    println("Skipping $name: missing ",
        join(relpath.(missing_files, @__DIR__), ", "))
    return false
end

# Makie bands do not take dates, so we plot days since 1 January 2020 and
# label the first of each month.
const ORIGIN = Date(2020, 1, 1)
day(dates) = Dates.value.(dates .- ORIGIN)
months = Date(2020, 2):Month(1):Date(2020, 7)
const MONTH_TICKS = (day(months), Dates.format.(months, "d u"))
# Every other month, for narrow panels.
const SHORT_TICKS = (day(months[2:2:end]), Dates.format.(months[2:2:end], "u"))

# Two or three ticks, for narrow axes whose labels would run together.
const FEW_TICKS = WilkinsonTicks(3; k_min = 2, k_max = 3)

# One variable from a summary table, over the given dates.
function series(table, variable; dates = nothing)
    rows = filter(r -> r.variable == variable, table)
    isnothing(dates) || filter!(r -> r.date in dates, rows)
    return sort!(rows, :date)
end

# A 90% band, a 50% band and the median as a line. Bands need more
# opacity to show on the dark background.
const BAND_ALPHA = DARK ? (0.3, 0.5) : (0.18, 0.3)
function quantile_bands!(axis, rows, colour; linestyle = :solid,
        opacity = 1)
    x = day(rows.date)
    wide, narrow = opacity .* BAND_ALPHA
    band!(axis, x, rows.q5, rows.q95; color = (colour, wide))
    band!(axis, x, rows.q25, rows.q75; color = (colour, narrow))
    lines!(axis, x, rows.median; color = colour, linewidth = 2,
        linestyle)
end

# The same intervals as outlines, to overlay on another fit's bands.
function quantile_outlines!(axis, rows, colour)
    x = day(rows.date)
    for (q, width) in ((:q5, 0.8), (:q95, 0.8), (:q25, 1.2), (:q75, 1.2))
        lines!(axis, x, rows[!, q]; color = colour, linewidth = width)
    end
    lines!(axis, x, rows.median; color = colour, linewidth = 2.2)
end

# Axis labels such as 20,000 rather than 2×10⁴.
with_commas(values) = [replace(string(round(Int, v)),
    r"(?<=\d)(?=(\d{3})+$)" => ",") for v in values]

function stacked_axes(figure, titles; ylabels = fill("", length(titles)))
    panel_axes = [Axis(figure[k, 1]; title = title, titlealign = :left,
            titlefont = :regular, titlesize = 17, ylabel = ylabel,
            xticks = MONTH_TICKS, xticklabelsvisible = k == length(titles),
            ytickformat = k == 1 ? Makie.automatic : with_commas)
        for (k, (title, ylabel)) in enumerate(zip(titles, ylabels))]
    linkxaxes!(panel_axes...)
    return panel_axes
end

observed_points!(axis, cases; alpha = 0.8) = scatter!(axis, day(cases.date),
    cases.confirm; color = (ink, alpha), markersize = 5)

threshold!(axis) = hlines!(axis, 1; color = (ink, 0.35), linestyle = :dash,
    linewidth = 1)

cases_file = path("data", "cases.csv")

# 1. EpiNow2 and Wren posteriors over the 120 observed days.
fit_files = [cases_file, path("epinow2", "results", "timeseries.csv"),
    path("results-wren", "timeseries-cpu-enzyme.csv")]
if inputs_present("fit", fit_files)
    cases = read_csv(cases_file)
    epinow2 = read_csv(fit_files[2])
    wren = read_csv(fit_files[3])
    # Infections include 14 seeding days before the data start. We show
    # the observed days only, so the three panels share an x axis.
    panels = [
        ("R", "Reproduction number"),
        ("infections", "Infections"),
        ("imputed_reports", "Reported cases"),
    ]
    figure = Figure(size = (900, 860))
    panel_axes = stacked_axes(figure[1, 1], last.(panels))
    threshold!(panel_axes[1])
    # EpiNow2 as filled bands and Wren as outlines on top, so the two stay
    # readable where they agree.
    observed_days = Set(cases.date)
    for (axis, (variable, _)) in zip(panel_axes, panels)
        quantile_bands!(axis, series(epinow2, variable; dates = observed_days),
            brick)
        quantile_outlines!(axis, series(wren, variable; dates = observed_days),
            teal)
    end
    observed_points!(panel_axes[3], cases)
    Legend(figure[0, 1],
        [[PolyElement(color = (brick, BAND_ALPHA[2])), LineElement(color = brick,
                linewidth = 2)],
            [LineElement(color = teal, linewidth = 2)],
            [MarkerElement(color = ink, marker = :circle, markersize = 6)]],
        ["EpiNow2 (Stan)", "Wren (Enzyme, CPU)", "Observed cases"];
        orientation = :horizontal, framevisible = false, labelsize = 15,
        patchsize = (28, 13))
    save_figure("fit", figure)
end

# 2. Prior predictive Rt and reported cases from the Wren model.

# A simulated draw up to the first zero after its peak. After that its
# cases flicker between 0 and 1, which only adds noise on a log scale.
function until_extinct(values)
    peak = argmax(values)
    last_day = findnext(iszero, values, peak)
    return isnothing(last_day) ? values : values[1:last_day]
end

prior_files = [cases_file, path("results-wren", "prior-predictive.csv"),
    path("results-wren", "prior-predictive-draws.csv")]
if inputs_present("prior-predictive", prior_files)
    cases = read_csv(cases_file)
    summary = read_csv(prior_files[2])
    draws = read_csv(prior_files[3])
    figure = Figure(size = (900, 660))
    panel_axes = stacked_axes(figure[1, 1],
        ["Reproduction number (log scale)", "Reported cases (log scale)"])
    # A log scale needs positive limits before it is set; the data reset
    # them once drawn.
    ylims!(panel_axes[1], 0.1, 10)
    panel_axes[1].yscale = log10
    panel_axes[1].yticks = ([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128],
        ["0.25", "0.5", "1", "2", "4", "8", "16", "32", "64", "128"])
    # Simulated cases include zeros, so we use a log scale that passes
    # through zero.
    panel_axes[2].yscale = Makie.pseudolog10
    panel_axes[2].yticks = [0, 10, 1_000, 100_000, 10_000_000]
    panel_axes[2].ytickformat = values -> [v == 0 ? "0" :
        "10" * Makie.UnicodeFun.to_superscript(string(round(Int, log10(v))))
        for v in values]
    threshold!(panel_axes[1])
    for (axis, variable) in zip(panel_axes, ["R", "cases"])
        quantile_bands!(axis, series(summary, variable), slate)
        for trajectory in groupby(series(draws, variable), :draw)
            values = until_extinct(trajectory.value)
            lines!(axis, day(trajectory.date)[eachindex(values)], values;
                color = (ink, 0.25), linewidth = 0.8)
        end
    end
    observed_points!(panel_axes[2], cases; alpha = 0.5)
    autolimits!(panel_axes[1])
    Legend(figure[0, 1],
        [[PolyElement(color = (slate, BAND_ALPHA[1])),
                LineElement(color = slate, linewidth = 2)],
            [LineElement(color = (ink, 0.4), linewidth = 1)],
            [MarkerElement(color = (ink, 0.5), marker = :circle,
                markersize = 6)]],
        ["Prior predictive (median, 50% and 90%)", "20 prior draws",
            "Observed cases"];
        orientation = :horizontal, framevisible = false, labelsize = 15,
        patchsize = (28, 13))
    save_figure("prior-predictive", figure; png = false)
end

# 3. Multi-location model: recovery of simulated Rt and parameters.
multi_dir = path("results-multi")
multi_files(prefix) = isdir(multi_dir) ?
    filter(f -> startswith(f, prefix), readdir(multi_dir)) : String[]
# The CPU Enzyme fit if there is one, otherwise any fit.
fit_runs = [match(r"^parameters-R-(S\d+-\w+-\w+)\.csv$", f)
    for f in multi_files("parameters-R-")]
fit_runs = sort([m[1] for m in fit_runs if !isnothing(m)];
    by = run -> !endswith(run, "cpu-enzyme"))
if isempty(fit_runs)
    println("Skipping multi-recovery: no results-multi/parameters-R-*.csv")
else
    run = first(fit_runs)
    # Every seed of that fit, drawn over each other.
    runs = filter(r -> isfile(path("results-multi", "parameters-$r.csv")),
        run .* ["", "-s2", "-s3"])
    rts = [rename(read_csv(path("results-multi", "parameters-R-$r.csv")),
        :q50 => :median) for r in runs]
    shareds = [read_csv(path("results-multi", "parameters-$r.csv"))
        for r in runs]
    locations = sort(unique(first(rts).location))
    columns = min(5, length(locations))
    figure = Figure(size = (1000, 300 + 190 * cld(length(locations), columns)))
    location_axes = map(enumerate(locations)) do (k, location)
        row, column = fldmod1(k, columns)
        axis = Axis(figure[1, 1][row, column]; title = "Location $location",
            titlealign = :left, titlefont = :regular, titlesize = 14,
            xticks = SHORT_TICKS,
            xticklabelsvisible = k > length(locations) - columns,
            yticklabelsvisible = column == 1)
        threshold!(axis)
        for rt in rts
            quantile_bands!(axis, sort(filter(r -> r.location == location,
                rt), :date), teal; opacity = 1 / length(rts))
        end
        rows = sort(filter(r -> r.location == location, first(rts)), :date)
        lines!(axis, day(rows.date), rows.truth; color = ink,
            linewidth = 1.5, linestyle = :dash)
        axis
    end
    linkaxes!(location_axes...)
    # Shared parameters as a 50% and 90% interval against the truth.
    labels = ["m" => "Mixing (m)", "α" => "GP magnitude",
        "ρ" => "GP length scale", "dispersion" => "Reporting overdispersion"]
    for (k, (name, label)) in enumerate(labels)
        axis = Axis(figure[2, 1][1, k]; title = label, titlealign = :left,
            titlefont = :regular, titlesize = 14, yticksvisible = false,
            yticklabelsvisible = false, ygridvisible = false, height = 60,
            xticks = FEW_TICKS)
        # One interval for each seed, from the top.
        heights = range(0.6, -0.6; length = length(shareds) + 2)[2:(end - 1)]
        for (shared, y) in zip(shareds, heights)
            row = only(filter(r -> r.variable == name, shared))
            linesegments!(axis, [row.q5, row.q95], [y, y]; color = teal,
                linewidth = 2)
            linesegments!(axis, [row.q25, row.q75], [y, y]; color = teal,
                linewidth = 6)
            scatter!(axis, [row.q50], [y]; color = teal, markersize = 9,
                strokecolor = paper, strokewidth = 1.5)
        end
        truth = only(filter(r -> r.variable == name, first(shareds))).truth
        vlines!(axis, truth; color = ink, linestyle = :dash,
            linewidth = 1.5)
        ylims!(axis, -1, 1)
    end
    Label(figure[0, 1], "Reproduction number by location";
        halign = :left, fontsize = 17, tellwidth = false)
    Legend(figure[3, 1],
        [[PolyElement(color = (teal, BAND_ALPHA[1])),
                LineElement(color = teal, linewidth = 2)],
            [LineElement(color = ink, linestyle = :dash, linewidth = 1.5)]],
        ["Posterior of each fit (median, 50% and 90%)", "Truth"];
        orientation = :horizontal, framevisible = false, labelsize = 15,
        patchsize = (28, 13))
    save_figure("multi-recovery", figure; png = false)
end

# 4. Multi-location model: time per log density and gradient by locations,
# with a line per backend, device and seed.
bench_files = path.("results-multi", multi_files("bench-"))
if isempty(bench_files)
    println("Skipping multi-scaling: no results-multi/bench-*.csv")
else
    timings = vcat(read_csv.(bench_files)...; cols = :union)
    filter!(r -> !ismissing(r.lp_and_grad_ms) && isfinite(r.lp_and_grad_ms),
        timings)
    # Enzyme gives every gradient, and Reactant compiles some of them.
    compiled = Dict("enzyme" => "", "reactant" => " with Reactant")
    timings.series = [uppercase(d) * compiled[b]
        for (b, d) in zip(timings.backend, timings.device)]
    colours = [
        "CPU" => brick,
        "CPU with Reactant" => slate,
        "GPU with Reactant" => teal,
    ]
    seeds = ["coupled" => (:solid, "Seed coupled to mixing"),
        "independent" => (:dash, "Seed per location")]
    # With one location the two seeds are the same model, so the single
    # location timing starts both lines.
    in_seed(r, seed) = r.seed == seed || r.locations == 1

    figure = Figure(size = (760, 560))
    axis = Axis(figure[1, 1]; xscale = log10, yscale = log10,
        xlabel = "Locations (120 days each)",
        ylabel = "Time per log density and gradient",
        xticks = ([1, 10, 100, 1000, 3000], ["1", "10", "100", "1k", "3k"]),
        yticks = (10.0 .^ (-2:4),
            ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s"]))
    # Linear scaling from the one-location CPU time without Reactant.
    reference = filter(r -> r.series == "CPU" && r.locations == 1,
        timings)
    if !isempty(reference)
        x = [1, maximum(timings.locations)]
        lines!(axis, x, first(reference.lp_and_grad_ms) .* x;
            color = (muted, 0.6), linewidth = 1, linestyle = :dot)
    end
    present = filter(c -> first(c) in timings.series, colours)
    for (name, colour) in present, (seed, (linestyle, _)) in seeds
        rows = sort(filter(r -> r.series == name && in_seed(r, seed),
            timings), :locations)
        nrow(rows) > 1 || continue
        scatterlines!(axis, rows.locations, rows.lp_and_grad_ms;
            color = colour, linestyle, linewidth = 2, markersize = 10,
            strokecolor = paper, strokewidth = 1)
    end
    legend_style = (; orientation = :horizontal, framevisible = false,
        labelsize = 14, patchsize = (26, 12), tellwidth = false)
    Legend(figure[-1, 1],
        [[LineElement(color = c, linewidth = 2),
            MarkerElement(color = c, marker = :circle, markersize = 8)]
            for (_, c) in present],
        first.(present); legend_style...)
    Legend(figure[0, 1],
        vcat([LineElement(color = ink, linestyle = s, linewidth = 2)
                for (_, (s, _)) in seeds],
            LineElement(color = (muted, 0.6), linestyle = :dot)),
        vcat([label for (_, (_, label)) in seeds], "Linear in locations");
        legend_style...)
    save_figure("multi-scaling", figure; png = false)
end

# 5. Prior draws from each submodel on its own, from submodel-priors.jl.
# Each figure is one short row: the draws as thin lines and their median.
using Statistics: median, quantile
submodel_file(name) = path("results-wren", "submodel-priors-$name.csv")

# `key` is the column along the x axis and `x` turns it into positions.
function draw_lines!(axis, table, key; x = identity, colour = slate)
    for one in groupby(table, :draw)
        lines!(axis, x(one[!, key]), one.value;
            color = (colour, DARK ? 0.12 : 0.08), linewidth = 0.7)
    end
    middle = combine(groupby(table, key; sort = false),
        :value => median => :value)
    lines!(axis, x(middle[!, key]), middle.value; color = colour,
        linewidth = 2.2)
end

small_axis(position, title; kwargs...) = Axis(position; title,
    titlealign = :left, titlefont = :regular, titlesize = 15, kwargs...)

function submodel_figure(draw_panels!, name, files...)
    inputs_present("submodel-$name", submodel_file.(collect(files))) ||
        return
    figure = Figure(size = (900, 300))
    draw_panels!(figure, map(read_csv ∘ submodel_file, files)...)
    save_figure("submodel-$name", figure; png = false)
end

submodel_figure("delays", "delays") do figure, delays
    for (k, name) in enumerate(["Generation interval",
            "Incubation and reporting", "Right truncation"])
        rows = filter(r -> r.delay == name, delays)
        axis = small_axis(figure[1, k], name; xlabel = "Days",
            xticks = 0:5:25,
            ylabel = k == 1 ? "Probability" : "")
        draw_lines!(axis, rows, :lag)
    end
end

# The Gaussian process on Rt, EpiNow2's default, and the weekly random walk.
for name in ("gaussian-process", "random-walk")
    submodel_figure(name, name) do figure, walk
        axis = small_axis(figure[1, 1], "Reproduction number";
            xticks = MONTH_TICKS, yscale = log10,
            yticks = ([0.25, 0.5, 1, 2, 4, 8],
                ["0.25", "0.5", "1", "2", "4", "8"]))
        threshold!(axis)
        draw_lines!(axis, walk, :date; x = day)
    end
end

submodel_figure("seed-infections", "seed-infections") do figure, seed
    axis = small_axis(figure[1, 1], "Infections before the first report";
        yscale = log10, ytickformat = with_commas,
        yticks = [1, 10, 100, 1_000, 10_000, 100_000],
        xticks = (day(unique(seed.date))[1:2:end],
            Dates.format.(unique(seed.date)[1:2:end], "d u")))
    draw_lines!(axis, seed, :date; x = day)
end

submodel_figure("renewal", "renewal") do figure, infections
    axis = small_axis(figure[1, 1], "Infections (log scale)";
        xticks = MONTH_TICKS, yscale = Makie.pseudolog10,
        yticks = ([0, 1e2, 1e4, 1e6, 1e8],
            ["0", "100", "10,000", "1,000,000", "100,000,000"]))
    draw_lines!(axis, infections, :date; x = day)
end

submodel_figure("day-of-week", "day-of-week") do figure, week
    weekdays = unique(week.weekday)
    position(names) = [findfirst(==(n), weekdays) for n in names]
    axis = small_axis(figure[1, 1], "Day-of-week multiplier";
        xticks = (eachindex(weekdays), weekdays), yscale = log10,
        yticks = ([0.1, 0.25, 0.5, 1, 2, 4], ["0.1", "0.25", "0.5", "1", "2", "4"]))
    threshold!(axis)
    draw_lines!(axis, week, :weekday; x = position)
    # A few draws put almost no weight on one day. We cut the axis at 0.1
    # so the bulk stays readable.
    ylims!(axis, 0.1, 5)
end

submodel_figure("truncation", "truncation") do figure, share
    axis = small_axis(figure[1, 1], "Share of reports made by the last day";
        xlabel = "Days before the last day", xreversed = true)
    draw_lines!(axis, share, :days_before_end)
end

# Counts are noisy, so we show the 90% interval of the draws, two draws as
# points and the fixed expected curve.
submodel_figure("observation", "observation") do figure, counts
    axis = small_axis(figure[1, 1], "Reported cases around a fixed mean";
        xticks = MONTH_TICKS, ytickformat = with_commas)
    by_day = combine(groupby(counts, :date),
        :value => (v -> quantile(v, 0.05)) => :q5,
        :value => (v -> quantile(v, 0.95)) => :q95,
        :expected => first => :expected)
    sort!(by_day, :date)
    band!(axis, day(by_day.date), by_day.q5, by_day.q95;
        color = (slate, BAND_ALPHA[1]))
    for (k, one) in enumerate(groupby(filter(r -> r.draw <= 2, counts),
            :draw))
        scatter!(axis, day(one.date), one.value; markersize = 6,
            color = (k == 1 ? slate : brick, 0.8))
    end
    lines!(axis, day(by_day.date), by_day.expected; color = ink,
        linewidth = 1.5)
end

# 6. Posterior pairs plot of a few parameters, EpiNow2 against Wren.
using PairPlots
pair_parameters = [
    "params[2]" => "Ascertainment",
    "params[3]" => "Over-\ndispersion",
    "params[4]" => "Population\n(millions)",
    "params[5]" => "GP\nmagnitude",
    "params[6]" => "GP length\nscale",
    "delay_params[1]" => "Generation\ntime shape",
    "delay_params[2]" => "Generation\ntime rate",
    "delay_params[7]" => "Truncation\nmeanlog",
    "delay_params[8]" => "Truncation\nsdlog",
]
# A table with one column per parameter, named by its label.
in_units(name, x) = name == "params[4]" ? x ./ 1e6 : x
pair_table(draws) = DataFrame([Symbol(label) => in_units(name, draws[!, name])
    for (name, label) in pair_parameters])

epinow2_draws = path("epinow2", "results", "draws.csv.gz")
wren_draws = path("results-wren", "draws-cpu-enzyme.csv.gz")
if inputs_present("pairs", [epinow2_draws])
    pair_series = Any[PairPlots.Series(pair_table(read_csv(epinow2_draws));
            label = "EpiNow2 (Stan)", color = (brick, 0.5),
            strokecolor = brick) =>
        (PairPlots.Contourf(sigmas = 1:2), PairPlots.MarginHist())]
    if isfile(wren_draws)
        # Long draws, one row per chain, iteration and parameter.
        wren = unstack(read_csv(wren_draws), [:chain, :iteration],
            :parameter, :value)
        push!(pair_series, PairPlots.Series(pair_table(wren);
                label = "Wren (Enzyme, CPU)", color = teal) =>
            (PairPlots.Contour(sigmas = 1:2, linewidth = 1.5),
                PairPlots.MarginStepHist(linewidth = 1.5)))
    else
        println("Pairs plot without Wren: missing ",
            relpath(wren_draws, @__DIR__))
    end
    figure = Figure(size = (900, 900), fontsize = 12)
    pairplot(figure[1, 1], pair_series...;
        bodyaxis = (; xticks = FEW_TICKS, yticks = FEW_TICKS,
            xticklabelrotation = π / 2),
        diagaxis = (; xticks = FEW_TICKS, xticklabelrotation = π / 2),
        legend = (; framevisible = false, labelsize = 15))
    save_figure("pairs", figure; png = false)
end

# 7. Posterior predictive cases from Wren as bands, with the observed cases.
if inputs_present("posterior-predictive", [cases_file, fit_files[3]])
    cases = read_csv(cases_file)
    wren = series(read_csv(fit_files[3]), "predicted_cases")
    if isempty(wren)
        println("Skipping posterior-predictive: no predicted_cases rows")
    else
        figure = Figure(size = (900, 340))
        axis = Axis(figure[1, 1]; xticks = MONTH_TICKS,
            ytickformat = with_commas)
        quantile_bands!(axis, wren, teal)
        observed_points!(axis, cases)
        Legend(figure[0, 1],
            [[PolyElement(color = (teal, BAND_ALPHA[2])),
                    LineElement(color = teal, linewidth = 2)],
                [MarkerElement(color = ink, marker = :circle,
                    markersize = 6)]],
            ["Wren posterior predictive (median, 50% and 90%)",
                "Observed cases"];
            orientation = :horizontal, framevisible = false,
            labelsize = 15, patchsize = (28, 13))
        save_figure("posterior-predictive", figure; png = false)
    end
end
