# Benchmark the model, with EpiNow2's default Gaussian process on Rt, with
# Enzyme on the CPU as the post shows it, and save what Wren prints. It is
# timed at the EpiNow2 posterior mean, as in `bench.jl`; `@bmodel` would
# time it at a draw from the prior.
#
#   julia -t 1 --project=. bmodel.jl
#
# Writes `results-wren/bmodel-output.txt` for the model as written and
# `results-wren/bmodel-output-optimised.txt` for the model after WrenOpt's
# `optimize_model`, which the fits use.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using Enzyme, WrenOpt
using Statistics: mean
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)

data = epinow2_data()
posterior_mean = mapcols(x -> [mean(x)], read_stan_draws())[1, :]
at = FromValues(stan_values(posterior_mean, data))
model = epinow2(data; rt_model = without_copies(gp_log_R(data.priors.rt,
    data.gp_basis.ϕ, data.gp_basis.hsgp, 1)))
for (suffix, m) in ("" => model, "-optimised" => optimize_model(model))
    result = benchmark_model(m, DEFAULT_AD; latent_source = at)
    output = repr(MIME"text/plain"(), result)
    write(joinpath(@__DIR__, "results-wren", "bmodel-output$suffix.txt"),
        output * "\n")
    println(output)
end
