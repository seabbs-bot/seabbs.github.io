# Site palette and a plain theme for the figures.
using CairoMakie

const teal, brick, slate = colorant"#1f6f8b", colorant"#b5432f", colorant"#4a5899"
const ink, paper = colorant"#1d2733", colorant"#fbfaf7"

set_theme!(Theme(
    fontsize = 13, backgroundcolor = paper,
    Axis = (
        backgroundcolor = paper, xgridvisible = false, ygridvisible = false,
        topspinevisible = false, rightspinevisible = false,
        leftspinecolor = (ink, 0.5), bottomspinecolor = (ink, 0.5),
        xtickcolor = (ink, 0.5), ytickcolor = (ink, 0.5),
    ),
))
