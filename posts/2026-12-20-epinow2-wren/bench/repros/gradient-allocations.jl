# Allocation per call: log density only, and the gradient, model as written.
const B = dirname(@__DIR__)
include(joinpath(B, "model.jl")); include(joinpath(B, "inputs.jl"))
include(joinpath(B, "stan.jl"))
using Enzyme, WrenCore, Profile
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
const LDP = WrenCore.LogDensityProblems
data = epinow2_data()
pm = mapcols(x -> [mean(x)], read_stan_draws())[1, :]
vm = VecModel(epinow2(data), DEFAULT_AD)
x = vector_parameters(vm, FromValues(stan_values(pm, data)))
LDP.logdensity(vm, x); LDP.logdensity_and_gradient(vm, x)
a_lp = @allocated LDP.logdensity(vm, x)
a_g = @allocated LDP.logdensity_and_gradient(vm, x)
println("lp: ", round(a_lp / 1024; digits = 1), " KiB, lp+grad: ",
    round(a_g / 1024; digits = 1), " KiB, dimension ", length(x))
Profile.Allocs.clear()
Profile.Allocs.@profile sample_rate = 1.0 LDP.logdensity_and_gradient(vm, x)
res = Profile.Allocs.fetch()
bytype = Dict{String, Tuple{Int, Int}}()
for a in res.allocs
    k = string(a.type)
    n, b = get(bytype, k, (0, 0))
    bytype[k] = (n + 1, b + a.size)
end
for (k, (n, b)) in first(sort(collect(bytype); by = p -> -p[2][2]), 12)
    println(rpad(first(k, 70), 72), n, " allocs, ", round(b / 1024; digits = 1), " KiB")
end
