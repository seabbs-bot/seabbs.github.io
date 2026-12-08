include("model.jl")
using Random, ForwardDiff, Mooncake
import Enzyme

# Simulate reports from the model, cut off at the last day.
strata, days = 4, 100
model = nowcast_model(nowcast_inputs(strata, days))
rng = Xoshiro(1)
params = (;
    innovations = 0.05 .* randn(rng, strata, days),
    ar_coefficient = 0.9, initial_log_R = fill(0.2, strata, 1),
)
expected = run_model(params, model; stop = days).expected
reports = rand.(rng, Poisson.(expected)) .*
    reported_by(days, strata, model.max_delay)

# The gradient of the log likelihood with respect to every parameter.
enzyme = Enzyme.gradient(
    Enzyme.Reverse, loglik, params, Enzyme.Const(model), Enzyme.Const(reports)
)[1]
cache = Mooncake.prepare_gradient_cache(loglik, params, model, reports)
_, (_, mooncake, _, _) = Mooncake.value_and_gradient!!(
    cache, loglik, params, model, reports
)

# Checked against ForwardDiff for the innovations.
reference = ForwardDiff.gradient(
    x -> loglik((; params..., innovations = x), model, reports),
    params.innovations,
)
println("Enzyme: ", enzyme.innovations ≈ reference)
println("Mooncake: ", mooncake.innovations ≈ reference)
