# Check the multi-location model.
#
#   julia --project=. multi-check.jl
#
# 1. With one location it is the single-location model: at five EpiNow2
#    posterior draws its log joint equals that of `epinow2` plus the prior
#    of the mixing share, which has nothing to mix, and the log Jacobian
#    n log(step_sd) of the non-centred steps.
# 2. On ten simulated locations, its Enzyme gradient matches ForwardDiff.
# 3. Under Reactant on the CPU, with the closed-form delays, its log density
#    and gradient match Enzyme.
#
# Writes `results-multi/check.csv`.
include(joinpath(@__DIR__, "multi-simulate.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff

# The largest difference relative to the largest value, as some gradient
# elements are near zero.
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
rows = NamedTuple[]

# == One location against `epinow2` ==

single_data = epinow2_data()
single = epinow2(single_data)
one_location = epinow2_multi(multi_data(single_data.population;
    cases = single_data.cases, log_I0_mean = single_data.log_I0_mean))
draws = CSV.read(joinpath(DATA_DIR, "check_draws.csv"), DataFrame)
m = 0.3
for row in eachrow(draws)
    values = stan_values(row, single_data)
    v(vn) = values[vn]
    step_sd, steps = v(@vn(rt.step_sd)), v(@vn(rt.steps))
    rt = VarNamedTuple(; log_R1 = v(@vn(rt.log_R1)), step_sd,
        noise = steps ./ step_sd)
    multi_values = VarNamedTuple(; rt, gt = v(@vn(gt)),
        mix = VarNamedTuple(; m),
        fraction_observed = [v(@vn(fraction_observed))],
        seed = v(@vn(seed)), dow = v(@vn(dow)), delay = v(@vn(delay)),
        trunc = v(@vn(trunc)), obs = v(@vn(obs)))
    lp_single = logjoint(single, FromValues(values))
    lp_multi = logjoint(one_location, FromValues(multi_values)) -
        logdensityof(Beta(2.0, 5.0), m) - length(steps) * log(step_sd)
    push!(rows, (; check = "one location vs epinow2 (log joint)",
        draw = row.draw, value = abs(lp_multi - lp_single)))
end

# == Ten locations: Enzyme against ForwardDiff, Reactant against Enzyme ==

(; data, truth) = simulate_locations(10)
model = epinow2_multi(data)
enzyme = VecModel(model, DEFAULT_AD)
x = vector_parameters(enzyme, FromValues(truth))
lp, grad = lp_and_grad(enzyme, x)
lp_fd, grad_fd = lp_and_grad(VecModel(model, AutoForwardDiff()), x)
push!(rows, (; check = "Enzyme vs ForwardDiff lp", draw = 0,
    value = abs(lp - lp_fd)))
push!(rows, (; check = "Enzyme vs ForwardDiff gradient (max rel)", draw = 0,
    value = relerr(grad, grad_fd)))

Reactant.set_default_backend("cpu")
closed = (; gamma = censored_gamma_by_rate, lognormal = censored_lognormal)
closed_model = epinow2_multi(simulate_locations(10; families = closed).data)
lp_rx, grad_rx = lp_and_grad(VecModel(closed_model, AutoReactant(DEFAULT_AD)),
    x)
push!(rows, (; check = "Reactant (closed form) vs Enzyme lp", draw = 0,
    value = abs(lp_rx - lp)))
push!(rows, (; check = "Reactant (closed form) vs Enzyme gradient (max rel)",
    draw = 0, value = relerr(grad_rx, grad)))

checks = DataFrame(rows)
mkpath(joinpath(@__DIR__, "results-multi"))
CSV.write(joinpath(@__DIR__, "results-multi", "check.csv"), checks)
show(checks; allcols = true)
println()
