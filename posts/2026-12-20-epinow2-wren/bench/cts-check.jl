# Check the ComposableTimeSeries random walks of `model.jl`.
#
#   julia --project=. cts-check.jl
#
# The daily and weekly walks are compared with the same walks written with a
# ComposableRecurrences `Recurrence`, by log density and gradient at five
# posterior draws of each EpiNow2 random walk fit.
#
# Writes `results-rw7/cts-check.csv`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
# Enzyme needs Reactant loaded here, as DataFrames is (EnzymeAD/Enzyme.jl#4341).
using DataFrames, Enzyme, Reactant

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))
read_draws(rw) = CSV.read(joinpath(@__DIR__, "epinow2", "results-$rw",
    "check_draws.csv"), DataFrame)
data = epinow2_data()
rows = NamedTuple[]

# == The walks against a ComposableRecurrences walk ==

const recurrence_walk = Recurrence([1.0])
@wren function recurrence_walk_log_R(prior, rw, days, strata)
    step_sd ~ prior.step_sd
    @iid steps ~ Normal(0.0, step_sd) size = (strata, days ÷ rw)
    walk = recurrence_walk(; history = zeros(strata, 1), add = steps)
    path = from_zero(walk)[:, 1 .+ (1:days) .÷ rw]
    return (level ~ around_mean(path, prior.log_R1))
end

for (name, rw) in (("rw1", 1), ("rw7", 7))
    vm(rt) = VecModel(epinow2(data; rt_model = rt(data.priors.rt, rw,
        data.days, 1)), DEFAULT_AD)
    cts, recurrence = vm(random_walk_log_R), vm(recurrence_walk_log_R)
    for row in eachrow(read_draws(name))
        x = vector_parameters(cts, FromValues(stan_values(row, data)))
        lp, grad = lp_and_grad(cts, x)
        lp_cr, grad_cr = lp_and_grad(recurrence, x)
        push!(rows, (; check = "$name CTS vs Recurrence", draw = row.draw,
            lp = abs(lp - lp_cr), grad = relerr(grad, grad_cr)))
    end
end

mkpath(joinpath(@__DIR__, "results-rw7"))
checks = DataFrame(rows)
CSV.write(joinpath(@__DIR__, "results-rw7", "cts-check.csv"), checks)
show(checks; allcols = true)
println()
