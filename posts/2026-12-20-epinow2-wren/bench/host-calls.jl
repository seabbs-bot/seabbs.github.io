# How much of a gradient called from Julia is the crossing into the compiled
# program and back, and how much is the model? Three timings with Reactant, at
# the posterior mean of the EpiNow2 fit: the model's gradient called from
# Julia, as the sampler does, a gradient of the same length with next to no
# work in it, and eight of the model's gradients in one compiled program.
#
#   julia -t 1 --project=. host-calls.jl gpu    # or cpu, the default
#
# Writes `results-wren/host-calls-DEVICE.csv`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using DataFrames, Enzyme, Reactant, WrenOpt
using LinearAlgebra: BLAS
using Statistics: mean, median
using WrenCore: VecModel, WrenCore, lp_and_grad

const DEVICE = isempty(ARGS) ? "cpu" : ARGS[1]
const STEPS = 8
BLAS.set_num_threads(1)
Reactant.set_default_backend(DEVICE)

data = epinow2_data()
posterior_mean = mapcols(x -> [mean(x)], read_stan_draws())[1, :]
at = FromValues(stan_values(posterior_mean, data))
model = optimize_model(epinow2(data;
    rt_model = gp_log_R(data.priors.rt, data.gp, 1)))
vecmodel = VecModel(model, AutoReactant(DEFAULT_AD); latent_source = at)
x = collect(vecmodel.sample)

function median_us(f, n)
    f(), f()
    return median([@elapsed(f()) for _ in 1:n]) * 1e6
end

half_square(x) = sum(abs2, x) / 2
function empty_gradient(x)
    result = Enzyme.gradient(Enzyme.ReverseWithPrimal, half_square, x)
    return result.val, only(result.derivs)
end
compiled_empty = @compile empty_gradient(Reactant.to_rarray(x))
function call_empty()
    value, gradient = compiled_empty(Reactant.to_rarray(x))
    return Float64(value), Array(gradient)
end

# Each gradient moves `x` a tiny amount, so none can be skipped.
extension = Base.get_extension(WrenCore, :WrenCoreReactantExt)
value_and_gradient = extension.ValueAndGradientCallable(
    vecmodel.lp_func, vecmodel.adtype)
function steps(value_and_gradient, x, size)
    gradient = zero(x)
    for _ in 1:STEPS
        _, gradient = value_and_gradient(x)
        x = x .+ size .* gradient
    end
    return x, gradient
end
size = Reactant.to_rarray(1e-12; track_numbers = true)
compiled_steps = @compile steps(
    value_and_gradient, Reactant.to_rarray(x), size)
call_steps() = map(Array,
    compiled_steps(value_and_gradient, Reactant.to_rarray(x), size))

_, expected = lp_and_grad(vecmodel, x)
_, last_gradient = call_steps()
isapprox(last_gradient, expected; rtol = 1e-4) ||
    error("The gradients in one program differ from the model's")

rows = DataFrame(
    timing = ["called from Julia", "called from Julia, next to no work",
        "in one compiled program"],
    device = DEVICE,
    gradient_us = [median_us(() -> lp_and_grad(vecmodel, x), 300),
        median_us(call_empty, 300), median_us(call_steps, 30) / STEPS])
CSV.write(joinpath(@__DIR__, "results-wren", "host-calls-$DEVICE.csv"), rows)
println(rows)
