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

# One variable from a summary table, over the given dates.
function series(table, variable; dates = nothing)
    rows = filter(r -> r.variable == variable, table)
    isnothing(dates) || filter!(r -> r.date in dates, rows)
    return sort!(rows, :date)
end

# A 90% band, a 50% band and the median as a line. Bands need more
# opacity to show on the dark background.
const BAND_ALPHA = DARK ? (0.3, 0.5) : (0.18, 0.3)
function quantile_bands!(axis, rows, colour; linestyle = :solid)
    x = day(rows.date)
    band!(axis, x, rows.q5, rows.q95; color = (colour, BAND_ALPHA[1]))
    band!(axis, x, rows.q25, rows.q75; color = (colour, BAND_ALPHA[2]))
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
prior_files = [cases_file, path("results-wren", "prior-predictive.csv"),
    path("results-wren", "prior-predictive-draws.csv")]
if inputs_present("prior-predictive", prior_files)
    cases = read_csv(cases_file)
    summary = read_csv(prior_files[2])
    draws = read_csv(prior_files[3])
    figure = Figure(size = (900, 660))
    panel_axes = stacked_axes(figure[1, 1],
        ["Reproduction number", "Reported cases (log scale)"])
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
            lines!(axis, day(trajectory.date), trajectory.value;
                color = (ink, 0.25), linewidth = 0.8)
        end
    end
    observed_points!(panel_axes[2], cases; alpha = 0.5)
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
