# Where does the time per gradient go in a NUTS fit, against the bench loop?
# Runs DynamicHMC on the WrenOpt model with a counting wrapper that times
# each lp + grad, for one chain on one thread and four chains on four.
const B = dirname(@__DIR__)
include(joinpath(B, "model.jl")); include(joinpath(B, "inputs.jl"))
include(joinpath(B, "stan.jl"))
using Enzyme, WrenOpt, WrenCore, DynamicHMC, Random
const LogDensityProblems = WrenCore.LogDensityProblems
using LinearAlgebra: BLAS, Diagonal
BLAS.set_num_threads(1)

mutable struct Counted{M}
    vm::M
    calls::Int
    ns::UInt64
end
LogDensityProblems.dimension(c::Counted) = LogDensityProblems.dimension(c.vm)
LogDensityProblems.capabilities(::Type{<:Counted}) =
    LogDensityProblems.LogDensityOrder{1}()
function LogDensityProblems.logdensity_and_gradient(c::Counted, x)
    t = time_ns()
    r = LogDensityProblems.logdensity_and_gradient(c.vm, x)
    c.ns += time_ns() - t
    c.calls += 1
    return r
end

data = epinow2_data()
fast = optimize_model(epinow2(data))
vm = VecModel(fast, DEFAULT_AD)
pm = mapcols(x -> [mean(x)], read_stan_draws())[1, :]
x0 = vector_parameters(vm, FromValues(stan_values(pm, data)))
println("runtime activity: ", vm.adtype)

# 1. The bench loop.
n = 5000
for _ in 1:200; LogDensityProblems.logdensity_and_gradient(vm, x0); end
st = @timed for _ in 1:n; LogDensityProblems.logdensity_and_gradient(vm, x0); end
println("loop: ", round(st.time / n * 1e6; digits = 1), " µs/grad, ",
    round(st.bytes / n / 1024; digits = 1), " KiB/grad, gc ",
    round(st.gctime / st.time; digits = 3))

warmup = DynamicHMC.default_warmup_stages(; init_steps = 75,
    middle_steps = 25, doubling_stages = 4, terminating_steps = 50,
    M = Diagonal, stepsize_adaptation = DynamicHMC.DualAveraging(; δ = 0.9))
run_chain(c, seed) = DynamicHMC.mcmc_with_warmup(Xoshiro(seed), c, 500;
    algorithm = DynamicHMC.NUTS(; max_depth = 12), warmup_stages = warmup,
    reporter = DynamicHMC.NoProgressReport(),
    initialization = (; q = copy(x0)))

# Compile.
c = Counted(WrenCore._copy_for_thread(vm), 0, UInt64(0))
DynamicHMC.mcmc_with_warmup(Xoshiro(0), c, 20;
    warmup_stages = DynamicHMC.default_warmup_stages(; init_steps = 20,
        middle_steps = 20, doubling_stages = 1, terminating_steps = 20,
        M = Diagonal), reporter = DynamicHMC.NoProgressReport(),
    initialization = (; q = copy(x0)))

function report(label, cs, st)
    calls = sum(c -> c.calls, cs)
    inside = sum(c -> c.ns, cs) / 1e9
    println(label, ": wall ", round(st.time; digits = 1), " s, ", calls,
        " grads, ", round(inside / calls * 1e6; digits = 1),
        " µs/grad inside, ", round(st.time * length(cs) / calls * 1e6;
            digits = 1), " µs/grad wall×chains, gc ",
        round(st.gctime / st.time; digits = 3), ", ",
        round(st.bytes / calls / 1024; digits = 1), " KiB/grad all in")
end

# 2. One chain, one thread.
c1 = Counted(WrenCore._copy_for_thread(vm), 0, UInt64(0))
st = @timed run_chain(c1, 1)
report("1 chain", [c1], st)

# 3. Four chains, four threads.
if Threads.nthreads() >= 4
    cs = [Counted(WrenCore._copy_for_thread(vm), 0, UInt64(0)) for _ in 1:4]
    st = @timed fetch.([Threads.@spawn run_chain(cs[j], j) for j in 1:4])
    report("4 chains", cs, st)
end
