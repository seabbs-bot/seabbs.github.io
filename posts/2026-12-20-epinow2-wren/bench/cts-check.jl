# Check the ComposableTimeSeries random walks of `model.jl`.
#
#   julia --project=. cts-check.jl
#
# 1. The daily and weekly walks against the same walks written with a
#    ComposableRecurrences `Recurrence`, which the fits used before: log
#    density and gradient at five posterior draws of each EpiNow2 random
#    walk fit.
# 2. The AR(1) walk with φ = 0 against EpiNow2's weekly walk fit: Rt and
#    infections, Enzyme against ForwardDiff and Reactant against Enzyme.
#
# Writes `results-rw7/cts-check.csv`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff

relerr(a, b) = maximum(abs.(a .- b) ./ abs.(b))
read_draws(rw) = CSV.read(joinpath(@__DIR__, "epinow2", "results-$rw",
    "check_draws.csv"), DataFrame)
data = epinow2_data()
rows = NamedTuple[]

# == The walks against a ComposableRecurrences walk ==

const recurrence_walk = Recurrence([1.0])
@wren function recurrence_walk_log_R(prior, knot_to_day, strata)
    step_sd ~ prior.step_sd
    @iid ε ~ Normal(0.0, 1.0) size = (strata, size(knot_to_day, 1))
    walk = recurrence_walk(; history = zeros(strata, 1),
        add = (step_sd .* ε) * knot_to_day)
    centre = vec(mean(walk; dims = 2))
    log_R_mean ~ MvNormalScale(prior.log_R1.μ .+ centre .- walk[:, 1],
        prior.log_R1.σ * I)
    return log_R_mean .+ walk .- centre
end

for (rw, knots) in (("rw1", data.knots.daily), ("rw7", data.knots.weekly))
    vm(rt) = VecModel(epinow2(data; rt_model = rt(data.priors.rt, knots, 1)),
        DEFAULT_AD)
    cts, recurrence = vm(random_walk_log_R), vm(recurrence_walk_log_R)
    for row in eachrow(read_draws(rw))
        x = vector_parameters(cts, FromValues(stan_values(row, data)))
        lp, grad = lp_and_grad(cts, x)
        lp_cr, grad_cr = lp_and_grad(recurrence, x)
        push!(rows, (; check = "$rw CTS vs Recurrence", draw = row.draw,
            Rt = missing, infections = missing, lp = abs(lp - lp_cr),
            grad = relerr(grad, grad_cr)))
    end
end

# == The AR(1) walk with φ = 0 against EpiNow2 ==

closed_form = epinow2_data(; families = (;
    gamma = censored_gamma_by_rate, lognormal = censored_lognormal))
ar_model(d) = epinow2(d; rt_model = ar_walk_log_R(
    merge(d.priors.rt, (; φ = Uniform(-1.0, 1.0))), d.knots.weekly, 1))
function ar_values(row)
    v = stan_values(row, data)
    (; ε, step_sd, log_R_mean) = v.data.rt.data
    return VarNamedTuple(merge(v.data, (; rt = VarNamedTuple(;
        step_sd, φ = [0.0], ε, log_R_mean))))
end
Reactant.set_default_backend("cpu")
model = ar_model(data)
enzyme = VecModel(model, DEFAULT_AD)
forward = VecModel(model, AutoForwardDiff())
reactant = VecModel(ar_model(closed_form), AutoReactant(DEFAULT_AD))
for row in eachrow(read_draws("rw7"))
    values = ar_values(row)
    tq = tracked_quantities(simulate(model, FromValues(values)))
    x = vector_parameters(enzyme, FromValues(values))
    lp, grad = lp_and_grad(enzyme, x)
    lp_fd, grad_fd = lp_and_grad(forward, x)
    lp_rx, grad_rx = lp_and_grad(reactant, x)
    Rt = relerr(vec(tq[:Rt]), stan_vector(row, "R", 120))
    infections = relerr(vec(tq[:latent_infections]),
        stan_vector(row, "infections", 134))
    push!(rows, (; check = "AR(1) φ = 0: Enzyme vs ForwardDiff",
        draw = row.draw, Rt, infections, lp = abs(lp - lp_fd),
        grad = relerr(grad, grad_fd)))
    push!(rows, (; check = "AR(1) φ = 0: Reactant vs Enzyme",
        draw = row.draw, Rt, infections, lp = abs(lp_rx - lp),
        grad = relerr(grad_rx, grad)))
end
mkpath(joinpath(@__DIR__, "results-rw7"))
checks = DataFrame(rows)
CSV.write(joinpath(@__DIR__, "results-rw7", "cts-check.csv"), checks)
show(checks; allcols = true)
println()
