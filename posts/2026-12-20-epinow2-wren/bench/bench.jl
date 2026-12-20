# Time the log density and its gradient on the CPU, with Enzyme and with
# Reactant, at the posterior mean of the EpiNow2 fit.
#
#   julia -t 1 --project=. bench.jl
#
# Writes `results-wren/bench-cpu.csv`. Each time is the fastest of repeated
# calls after compilation, from `Wren.benchmark_model` (`@bmodel`). Reactant
# takes the closed-form delays of `closed-form-delays.jl`, as it cannot trace
# CensoredDistributions; Enzyme is timed with both.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
using Enzyme, ForwardDiff, Reactant
using ADTypes: AutoForwardDiff
using LinearAlgebra: BLAS
using Statistics: mean

BLAS.set_num_threads(1)
Reactant.set_default_backend("cpu")

censored = epinow2_data()
closed_form = epinow2_data(; families = (;
    gamma = censored_gamma_by_rate, lognormal = censored_lognormal))
draws = read_stan_draws()
posterior_mean = mapcols(x -> [mean(x)], draws)[1, :]
at = FromValues(stan_values(posterior_mean, censored))

backends = [
    ("Enzyme", "CensoredDistributions", censored, DEFAULT_AD),
    ("ForwardDiff", "CensoredDistributions", censored, AutoForwardDiff()),
    ("Enzyme", "closed form", closed_form, DEFAULT_AD),
    ("Reactant (Enzyme)", "closed form", closed_form,
        AutoReactant(DEFAULT_AD)),
]
rows = map(backends) do (name, delays, data, adtype)
    t0 = time()
    try
        b = benchmark_model(epinow2(data), adtype; latent_source = at,
            seconds = 5)
        (; backend = name, delays, lp_us = b.lp_bench.time * 1e6,
            lp_and_grad_us = b.lp_and_grad_bench.time * 1e6,
            setup_s = time() - t0, error = "")
    catch e
        msg = first(sprint(showerror, e), 300)
        @warn "$name failed" msg
        (; backend = name, delays, lp_us = NaN, lp_and_grad_us = NaN,
            setup_s = time() - t0, error = msg)
    end
end |> DataFrame

mkpath(joinpath(@__DIR__, "results-wren"))
CSV.write(joinpath(@__DIR__, "results-wren", "bench-cpu.csv"), rows)
show(rows; allcols = true)
println()
