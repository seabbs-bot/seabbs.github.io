# What runtime activity costs the gradient: the model as written with
# runtime activity (as Wren picks it) against the same model with its
# three causes removed: CR's `Depletion` alias (patched as in the draft CR
# issue), the Gaussian process basis passed as a NamedTuple (split here),
# and WrenOpt's traced density (not used).
const B = dirname(@__DIR__)
include(joinpath(B, "model.jl")); include(joinpath(B, "inputs.jl"))
include(joinpath(B, "stan.jl"))
using Enzyme, WrenOpt, WrenCore
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
const LDP = WrenCore.LogDensityProblems
data = epinow2_data()
pm = mapcols(x -> [mean(x)], read_stan_draws())[1, :]
at = FromValues(stan_values(pm, data))

function timeloop(label, vm, x; n = 5000)
    for _ in 1:200; LDP.logdensity_and_gradient(vm, x); end
    st = @timed for _ in 1:n; LDP.logdensity_and_gradient(vm, x); end
    lp, g = LDP.logdensity_and_gradient(vm, x)
    println(rpad(label, 34), round(st.time / n * 1e6; digits = 1),
        " µs/grad, ", round(st.bytes / n / 1024; digits = 1),
        " KiB/grad, gc ", round(st.gctime / st.time; digits = 3))
    return lp, g
end

plain = VecModel(epinow2(data), DEFAULT_AD)
x = vector_parameters(plain, at)
println("plain adtype: ", plain.adtype)
lp0, g0 = timeloop("plain, runtime activity", plain, x)
fast = VecModel(optimize_model(epinow2(data)), DEFAULT_AD)
timeloop("WrenOpt, runtime activity", fast, x)

@wren function gp_split(prior, ϕ, ω, strata)
    α ~ prior.α
    ρ ~ prior.ρ
    @iid η ~ Normal(0.0, 1.0) size = (strata, length(ω))
    walk = (η .* matern32_weights(α, ρ, ω)') * ϕ
    centre = vec(mean(walk; dims = 2))
    log_R_mean ~ MvNormalScale(prior.log_R1.μ .+ centre .- walk[:, 1],
        prior.log_R1.σ * I)
    return log_R_mean .+ walk .- centre
end
const CR = ComposableRecurrences
CR._float_param(x::CR.PerStratum{<:AbstractArray{<:AbstractFloat}}) =
    CR.PerStratum(copy(x.x))
WrenCore.set_auto_runtime_activity!(false)
split = epinow2(data; rt_model = gp_split(data.priors.rt, data.gp_basis.ϕ,
    data.gp_basis.ω, 1))
static = VecModel(split, DEFAULT_AD)
println("static adtype: ", static.adtype)
lp1, g1 = timeloop("plain, no runtime activity", static, x)
println("lp diff ", abs(lp1 - lp0), ", grad max rel ",
    maximum(abs.(g1 .- g0)) / maximum(abs.(g0)))
