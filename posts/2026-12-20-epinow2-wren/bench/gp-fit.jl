# Fit the Wren model with EpiNow2's Gaussian process on Rt: `fit.jl` with
# the Rt submodel swapped, the Gaussian process parameters summarised under
# EpiNow2's Stan names, and results written to `results-gp/`.
#
#   julia -t 4 --project=. gp-fit.jl enzyme
#   julia -t 4 --project=. gp-fit.jl reactant
src = read(joinpath(@__DIR__, "fit.jl"), String)
function swap(src, old, new)
    @assert count(old, src) == 1 "expected one `$old` in fit.jl"
    return replace(src, old => new)
end
src = swap(src, "include(joinpath(@__DIR__, \"inputs.jl\"))\n",
    "include(joinpath(@__DIR__, \"inputs.jl\"))\n" *
    "include(joinpath(@__DIR__, \"gp.jl\"))\n" *
    "include(joinpath(@__DIR__, \"gp-model.jl\"))\n")
src = swap(src, "model = epinow2(data)", "model = epinow2_gp_model(data)")
src = swap(src, "\"params[4]\" => pick(@vn(rt.step_sd)),",
    "\"params[4]\" => pick(@vn(rt.α)),\n    " *
    "\"params[5]\" => pick(@vn(rt.ρ)),")
src = swap(src, "@vn(rt.steps), i)\n        for i in 1:size(data.knot_to_day, 1)]",
    "@vn(rt.η), i)\n        for i in 1:size(draw_array(chain, @vn(rt.η)), 3)]")
src = swap(src, "\"state_rw_steps[", "\"state_gp_eta[")
src = swap(src, "joinpath(@__DIR__, \"results-wren\")",
    "joinpath(@__DIR__, \"results-gp\")")
include_string(Main, src, joinpath(@__DIR__, "fit.jl"))
