# Time the log density and its gradient of the model, with EpiNow2's
# default Gaussian process on Rt, at the posterior mean of the EpiNow2 fit,
# with Enzyme, ForwardDiff and Reactant, as written and optimised by WrenOpt.
#
#   julia -t 1 --project=. bench.jl                 # all backends, CPU
#   julia -t 1 --project=. bench.jl reactant gpu    # on a CUDA machine
#
# The first argument picks one backend (enzyme, forwarddiff or reactant) and
# the second the device for Reactant (cpu or gpu). Writes
# `results-wren/bench-DEVICE[-BACKEND].csv` and a versions file. Each time
# is the fastest of repeated calls after compilation, from
# `Wren.benchmark_model` (`@bmodel`). The model's delays are in closed form
# (`closed-form-delays.jl`); Enzyme and ForwardDiff are also timed with
# CensoredDistributions' delays, which Reactant cannot trace. `optimised`
# marks the model after `optimize_model`, which the fits use.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "versions.jl"))
import CensoredDistributions, Distributions
using Enzyme, ForwardDiff, Reactant, WrenOpt
using ADTypes: AutoForwardDiff
using LinearAlgebra: BLAS
using Statistics: mean

const BACKEND = isempty(ARGS) ? "all" : ARGS[1]
const DEVICE = length(ARGS) < 2 ? "cpu" : ARGS[2]
DEVICE == "gpu" && BACKEND != "reactant" &&
    error("Enzyme and ForwardDiff run on the CPU only; use `reactant gpu`")
BLAS.set_num_threads(1)
Reactant.set_default_backend(DEVICE)

closed_form = epinow2_data()
gamma_distribution(shape, rate) = Distributions.Gamma(shape, inv(rate))
lognormal_distribution(μ, σ) = Distributions.LogNormal(μ, σ)
censored = epinow2_data(; families = (;
    gamma = gamma_distribution, lognormal = lognormal_distribution))
draws = read_stan_draws()
posterior_mean = mapcols(x -> [mean(x)], draws)[1, :]
at = FromValues(stan_values(posterior_mean, censored))

# The Rt model without the copies Enzyme does not need, as in `fit.jl`.
rt_model(d) = without_copies(gp_log_R(d.priors.rt, d.gp_basis.ϕ,
    d.gp_basis.hsgp, 1))

backends = filter(b -> BACKEND in ("all", first(b)), [
    ("enzyme", "CensoredDistributions", censored, DEFAULT_AD, false),
    ("enzyme", "CensoredDistributions", censored, DEFAULT_AD, true),
    ("forwarddiff", "CensoredDistributions", censored, AutoForwardDiff(),
        false),
    ("enzyme", "closed form", closed_form, DEFAULT_AD, false),
    ("enzyme", "closed form", closed_form, DEFAULT_AD, true),
    ("reactant", "closed form", closed_form, AutoReactant(DEFAULT_AD), false),
    ("reactant", "closed form", closed_form, AutoReactant(DEFAULT_AD), true),
])
rows = map(backends) do (name, delays, data, adtype, optimised)
    t0 = time()
    try
        model = epinow2(data; rt_model = rt_model(data))
        b = benchmark_model(optimised ? optimize_model(model) : model,
            adtype; latent_source = at, seconds = 5)
        (; backend = name, device = DEVICE, delays, optimised,
            lp_us = b.lp_bench.time * 1e6,
            lp_and_grad_us = b.lp_and_grad_bench.time * 1e6,
            setup_s = time() - t0, error = "")
    catch e
        msg = first(sprint(showerror, e), 300)
        @warn "$name failed" msg
        (; backend = name, device = DEVICE, delays, optimised, lp_us = NaN,
            lp_and_grad_us = NaN,
            setup_s = time() - t0, error = msg)
    end
end |> DataFrame

out = joinpath(@__DIR__, "results-wren")
mkpath(out)
run = BACKEND == "all" ? DEVICE : "$DEVICE-$BACKEND"
CSV.write(joinpath(out, "bench-$run.csv"), rows)
write_versions(joinpath(out, "versions-bench-$run.txt");
    devices = Reactant.XLA.device_kind.(Reactant.devices()))
show(rows; allcols = true)
println()
