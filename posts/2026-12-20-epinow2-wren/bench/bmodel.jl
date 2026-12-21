# Benchmark the model with Enzyme on the CPU as the post shows it, and save
# what Wren prints. It is timed at the EpiNow2 posterior mean, as in
# `bench.jl`; `@bmodel` would time it at a draw from the prior.
#
#   julia -t 1 --project=. bmodel.jl
#
# Writes `results-wren/bmodel-output.txt`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "stan.jl"))
using Enzyme
using Statistics: mean
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)

data = epinow2_data()
posterior_mean = mapcols(x -> [mean(x)], read_stan_draws())[1, :]
at = FromValues(stan_values(posterior_mean, data))
result = benchmark_model(epinow2(data), DEFAULT_AD; latent_source = at)

output = repr(MIME"text/plain"(), result)
write(joinpath(@__DIR__, "results-wren", "bmodel-output.txt"), output * "\n")
println(output)
