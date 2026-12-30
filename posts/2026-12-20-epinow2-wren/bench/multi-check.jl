# Check the multi-location model.
#
#   julia --project=. multi-check.jl
#
# 1. With one location it is the single-location model: at five posterior
#    draws of EpiNow2's fit its log joint equals that of `epinow2` plus the
#    prior of the mixing share, which has nothing to mix.
# 2. On ten simulated locations, its Enzyme gradient matches ForwardDiff and Mooncake.
# 3. Under Reactant on the CPU, with the delay types it can trace, its log
#    density and gradient match Enzyme.
#
# Writes `results-multi/check.csv`.
include(joinpath(@__DIR__, "multi-simulate.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using DataFrames, Enzyme, ForwardDiff, Mooncake, Reactant
using ADTypes: AutoForwardDiff, AutoMooncake

# The largest difference relative to the largest value, as some gradient
# elements are near zero.
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
rows = NamedTuple[]

# == One location against `epinow2` ==

single_data = epinow2_data()
single = epinow2(single_data)
one_location = epinow2_multi(multi_data(single_data.population_mean;
    cases = single_data.cases, log_I0_mean = single_data.log_I0_mean))
draws = CSV.read(joinpath(DATA_DIR, "check_draws.csv"), DataFrame)
m = 0.3
for row in eachrow(draws)
    values = stan_values(row, single_data)
    v(vn) = values[vn]
    multi_values = VarNamedTuple(; rt = v(@vn(rt)), gt = v(@vn(gt)),
        mix = VarNamedTuple(; m),
        fraction_observed = [v(@vn(fraction_observed))],
        relative_population = v(@vn(relative_population)),
        seed = v(@vn(seed)), dow = v(@vn(dow)), delay = v(@vn(delay)),
        trunc = v(@vn(trunc)), obs = v(@vn(obs)))
    lp_single = logjoint(single, FromValues(values))
    lp_multi = logjoint(one_location, FromValues(multi_values)) -
        logdensityof(Beta(2.0, 5.0), m)
    push!(rows, (; check = "one location vs epinow2 (log joint)",
        draw = row.draw, value = abs(lp_multi - lp_single)))
end

# == Ten locations: Enzyme against ForwardDiff and Mooncake, Reactant against Enzyme ==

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

lp_mc, grad_mc = lp_and_grad(VecModel(model, AutoMooncake()), x)
push!(rows, (; check = "Enzyme vs Mooncake lp", draw = 0,
    value = abs(lp - lp_mc)))
push!(rows, (; check = "Enzyme vs Mooncake gradient (max rel)", draw = 0,
    value = relerr(grad, grad_mc)))

Reactant.set_default_backend("cpu")
lp_rx, grad_rx = lp_and_grad(VecModel(model, AutoReactant(DEFAULT_AD)), x)
push!(rows, (; check = "Reactant vs Enzyme lp", draw = 0,
    value = abs(lp_rx - lp)))
push!(rows, (; check = "Reactant vs Enzyme gradient (max rel)",
    draw = 0, value = relerr(grad_rx, grad)))

checks = DataFrame(rows)
mkpath(joinpath(@__DIR__, "results-multi"))
CSV.write(joinpath(@__DIR__, "results-multi", "check.csv"), checks)
show(checks; allcols = true)
println()
