# Light and dark colours from theme.scss and theme-dark.scss.
using CairoMakie

const DARK = "--dark" in ARGS
const teal = DARK ? colorant"#6fb3cc" : colorant"#1f6f8b"
const slate = DARK ? colorant"#9aa5e6" : colorant"#4a5899"
const brick = DARK ? colorant"#e08a74" : colorant"#b5432f"
const ink = DARK ? colorant"#e6e2d8" : colorant"#1d2733"
const paper = DARK ? colorant"#141a21" : colorant"#fbfaf7"
const gridline = DARK ? colorant"#2c3540" : colorant"#e4e1d8"
const ochre = DARK ? colorant"#e3b76a" : colorant"#9a6416"
const muted = DARK ? colorant"#a3a9b4" : colorant"#6b7280"

set_theme!(Theme(
    fontsize = 15, backgroundcolor = paper, textcolor = ink,
    Axis = (
        backgroundcolor = paper, xgridvisible = false, ygridcolor = gridline,
        topspinevisible = false, rightspinevisible = false, leftspinevisible = false,
        bottomspinecolor = gridline, xtickcolor = muted, ytickcolor = muted,
        xticklabelcolor = muted, yticklabelcolor = muted,
        xlabelcolor = ink, ylabelcolor = ink, titlecolor = ink,
    ),
))

# `PLOT_ONLY=a,b` saves only the figures named.
const ONLY = split(get(ENV, "PLOT_ONLY", ""), ","; keepempty = false)

function save_figure(name, figure; png = true)
    isempty(ONLY) || name in ONLY || return nothing
    stem = joinpath(@__DIR__, "..", name)
    mktempdir(dirname(stem); prefix = ".figure-") do directory
        svg = joinpath(directory, "figure.svg")
        save(svg, figure)
        Base.Filesystem.rename(svg, stem * (DARK ? "-dark.svg" : "-light.svg"))
        if png && !DARK
            preview = joinpath(directory, "figure.png")
            save(preview, figure; px_per_unit = 2)
            Base.Filesystem.rename(preview, stem * ".png")
        end
    end
end
