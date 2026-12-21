# Rt processes from ComposableTimeSeries blocks, as Wren submodels. Wren
# draws the noise as an `@iid` array and the blocks turn it into the walk.
#
# Needs ComposableTimeSeries, which is not in Project.toml yet:
#   Pkg.add(url = "https://github.com/EpiAware/ComposableTimeSeries.jl",
#       rev = "65bdd9b")
using Wren, Wren.Dists
using LinearAlgebra: I
using Statistics: mean
import ComposableTimeSeries as CTS
using ComposableTimeSeries: AR, Difference, RandomWalk

# The blocks, built once outside the model as ComposableRecurrences
# operators are.
const weekly_walk = RandomWalk()
const weekly_ar = AR(1)
const summed = Difference(1)

# The weekly random walk as a CTS RandomWalk block, driven by standard
# normal draws on the knots, centred as model.jl's walk.
@wren function cts_random_walk_log_R(prior, knot_to_day, strata)
    step_sd ~ prior.step_sd
    @iid ε ~ Normal(0.0, 1.0) size = (strata, size(knot_to_day, 1))
    walk = CTS.simulate(weekly_walk, (; σ = step_sd), ε * knot_to_day;
        history = zeros(strata, 1))
    shift = vec(mean(walk; dims = 2))
    log_R_mean ~ MvNormalScale(prior.log_R1.μ .+ shift, prior.log_R1.σ * I)
    return log_R_mean .+ walk .- shift
end

# An AR(1) on the weekly changes in log Rt, summed with a Difference block.
@wren function cts_ar_walk_log_R(prior, knot_to_day, strata)
    step_sd ~ prior.step_sd
    @iid φ ~ prior.φ size = 1
    @iid ε ~ Normal(0.0, 1.0) size = (strata, size(knot_to_day, 1))
    steps = CTS.simulate(weekly_ar, (; φ, σ = step_sd), ε;
        history = zeros(strata, 1))
    walk = CTS.simulate(summed, (;), nothing;
        input = steps * knot_to_day, history = zeros(strata, 1))
    shift = vec(mean(walk; dims = 2))
    log_R_mean ~ MvNormalScale(prior.log_R1.μ .+ shift, prior.log_R1.σ * I)
    return log_R_mean .+ walk .- shift
end
