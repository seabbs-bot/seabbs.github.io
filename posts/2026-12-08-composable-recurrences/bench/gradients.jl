# Run the same gradient checks as the benchmark without timing a sweep.
isempty(ARGS) && append!(ARGS, ("mac", "cpu"))
include(joinpath(@__DIR__, "run.jl"))

checks = check_gradients()
display(checks)
