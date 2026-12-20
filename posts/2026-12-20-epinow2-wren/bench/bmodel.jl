# Benchmark the model with Enzyme on the CPU as the post shows it, and save
# what Wren prints.
#
#   julia -t 1 --project=. bmodel.jl
#
# Writes `results-wren/bmodel-output.txt`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
using Enzyme
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)

data = epinow2_data()
result = @bmodel epinow2(data) DEFAULT_AD

output = repr(MIME"text/plain"(), result)
write(joinpath(@__DIR__, "results-wren", "bmodel-output.txt"), output * "\n")
println(output)
