# Time the log likelihood of model.jl and its gradient in the innovations
# over a range of strata on one device, and write results-, checks- and
# versions-<machine>-<device> files here.
#
#   julia -t 1 --project=. run.jl <machine> <device>
#
# `device` is `cpu` (Float64, with the hand-written version of
# handwritten.jl), `metal` (Apple GPU, Float32, forward only) or `cuda`
# (NVIDIA GPU, Float32).
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "handwritten.jl"))
using ComposableRecurrences: convert_floats
import Enzyme, ForwardDiff, Mooncake
using KernelAbstractions, Adapt, Functors, Reactant
using CSV, DataFrames, Pkg, Random
using LinearAlgebra: BLAS

const MACHINE, DEVICE = ARGS[1], ARGS[2]
const DAYS = 100
const STRATA = [1, 3, 10, 30, 100, 300, 1_000, 3_000]
const F = DEVICE == "cpu" ? Float64 : Float32
# One thread for Julia and for BLAS, which the dense coupling calls.
BLAS.set_num_threads(1)

DEVICE == "metal" && @eval using Metal
DEVICE == "cuda" && @eval using CUDA
Reactant.set_default_backend(DEVICE == "cuda" ? "gpu" : "cpu")
const Dev = DEVICE == "metal" ? MtlArray : DEVICE == "cuda" ? CuArray : nothing
to_device(x) = Dev === nothing ? convert_floats(F, x) :
    adapt(Dev, convert_floats(F, x))
sync() = DEVICE == "metal" ? Metal.synchronize() :
    DEVICE == "cuda" ? CUDA.synchronize() : nothing

# Parameters and reports simulated from the model, truncated at the last day.
function simulate(strata; days = DAYS, rng = Xoshiro(1))
    model = nowcast_model(nowcast_inputs(strata, days))
    params = (;
        innovations = 0.05 .* randn(rng, strata, days),
        ar_coefficient = 0.9, initial_log_R = fill(0.2, strata, 1),
    )
    expected = run_model(params, model; stop = days).expected
    reports = rand.(rng, Poisson.(expected)) .*
        reported_by(days, strata, model.max_delay)
    return params, model, float.(reports)
end

# The log likelihood as a function of the innovations alone.
function loglik_innovations(innovations, fixed, model, reports)
    return loglik((; fixed..., innovations), model, reports)
end
fixed_params(params) = (; params.ar_coefficient, params.initial_log_R)

# Minimum time over runs after a warm-up: at least 3, up to 2 s or 50 runs.
function best_time(f)
    f()
    sync()
    best, total, n = Inf, 0.0, 0
    while n < 3 || (total < 2 && n < 50)
        t0 = time_ns()
        f()
        sync()
        dt = (time_ns() - t0) / 1.0e9
        best, total, n = min(best, dt), total + dt, n + 1
    end
    return best
end

# Each task is a name and a function of (params, model, reports) on the
# device that returns the closure to time, after any preparation.
enzyme_mode = Dev === nothing ? Enzyme.Reverse :
    Enzyme.set_runtime_activity(Enzyme.Reverse)
function enzyme(params, model, reports)
    fixed = fixed_params(params)
    return () -> Enzyme.gradient(
        enzyme_mode, loglik_innovations, params.innovations,
        Enzyme.Const(fixed), Enzyme.Const(model), Enzyme.Const(reports)
    )[1]
end
function mooncake(params, model, reports)
    fixed = fixed_params(params)
    args = (params.innovations, fixed, model, reports)
    cache = Mooncake.prepare_gradient_cache(loglik_innovations, args...)
    return () -> Mooncake.value_and_gradient!!(
        cache, loglik_innovations, args...
    )[2][2]
end
function reactant(params, model, reports)
    fixed = fixed_params(params)
    grad(x, fixed, model, reports) = Enzyme.gradient(
        Enzyme.Reverse, loglik_innovations, x, Enzyme.Const(fixed),
        Enzyme.Const(model), Enzyme.Const(reports)
    )[1]
    traced = Reactant.to_rarray.((params.innovations, fixed, model, reports))
    compiled = Reactant.@compile raise = true raise_first = true grad(
        traced...
    )
    return () -> compiled(traced...)
end
# The hand-written loop, its hand-written gradient, and Enzyme and Mooncake
# differentiating the loop directly.
function hand(params, model, reports)
    inputs = hand_inputs(params, model, size(reports, 3))
    strata, days = size(params.innovations)
    work = hand_workspace(strata, days, size(inputs.seed, 2))
    return work, inputs
end
function hand_forward(params, model, reports)
    work, inputs = hand(params, model, reports)
    return () -> hand_loglik!(
        work, params.innovations, params.ar_coefficient, inputs, reports
    )
end
function hand_adjoint(params, model, reports)
    work, inputs = hand(params, model, reports)
    return () -> hand_gradient!(
        work, params.innovations, params.ar_coefficient, inputs, reports
    )
end
# The loop with its own work arrays, as a pure function for AD.
function hand_loglik(innovations, ar_coefficient, inputs, reports)
    work = hand_workspace(size(innovations)..., size(inputs.seed, 2))
    return hand_loglik!(work, innovations, ar_coefficient, inputs, reports)
end
function hand_enzyme(params, model, reports)
    _, inputs = hand(params, model, reports)
    return () -> Enzyme.gradient(
        Enzyme.Reverse, hand_loglik, params.innovations,
        Enzyme.Const(params.ar_coefficient), Enzyme.Const(inputs),
        Enzyme.Const(reports)
    )[1]
end
function hand_mooncake(params, model, reports)
    _, inputs = hand(params, model, reports)
    args = (params.innovations, params.ar_coefficient, inputs, reports)
    cache = Mooncake.prepare_gradient_cache(hand_loglik, args...)
    return () -> Mooncake.value_and_gradient!!(cache, hand_loglik, args...)[2][2]
end

const TASKS = Dict(
    "cpu" => [
        ("Package", "forward") => (p, m, r) -> () -> loglik(p, m, r),
        ("Mooncake", "gradient") => mooncake,
        ("Enzyme", "gradient") => enzyme,
        ("Reactant", "gradient") => reactant,
        ("Hand-written", "forward") => hand_forward,
        ("Hand-written", "gradient") => hand_adjoint,
        ("Enzyme on hand-written", "gradient") => hand_enzyme,
        ("Mooncake on hand-written", "gradient") => hand_mooncake,
    ],
    "metal" => [("Package", "forward") => (p, m, r) -> () -> loglik(p, m, r)],
    "cuda" => [
        ("Package", "forward") => (p, m, r) -> () -> loglik(p, m, r),
        ("Mooncake", "gradient") => mooncake,
        ("Enzyme", "gradient") => enzyme,
        ("Reactant", "gradient") => reactant,
    ],
)[DEVICE]

short(e) = first(replace(first(split(sprint(showerror, e), '\n')), ',' => ';'), 200)

# Each gradient at 3 strata against ForwardDiff on the host in Float64.
function check_gradients(strata = 3)
    params, model, reports = simulate(strata)
    fixed = fixed_params(params)
    ref = ForwardDiff.gradient(
        x -> loglik_innovations(x, fixed, model, reports), params.innovations
    )
    on_device = to_device.((params, model, reports))
    rows = []
    for ((name, task), make) in TASKS
        task == "gradient" || continue
        err = try
            g = make(on_device...)()
            g isa Tuple && (g = g[2])
            maximum(abs.(Array(g) .- ref)) / maximum(abs.(ref))
        catch e
            println("check $name failed: ", short(e))
            NaN
        end
        println("check $name: max rel err vs ForwardDiff = $err")
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            strata, days = DAYS, max_rel_err = err))
    end
    return DataFrame(rows)
end

function run_all(; failed = Set{String}())
    rows = []
    record(name, task, strata, t, note = "") = begin
        println(rpad(name, 26), rpad(task, 10), lpad(strata, 6), "  ", t, " ",
            note)
        flush(stdout)
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            task, strata, days = DAYS, seconds = t, note))
    end
    for strata in STRATA
        data = to_device.(simulate(strata))
        for ((name, task), make) in TASKS
            # A backend that failed at a smaller size is not tried again.
            name in failed && continue
            t, note = try
                best_time(make(data...)), ""
            catch e
                push!(failed, name)
                NaN, short(e)
            end
            record(name, task, strata, t, note)
        end
    end
    return DataFrame(rows)
end

function write_versions(path)
    deps = Dict(p.name => p.version for p in values(Pkg.dependencies()))
    open(path, "w") do io
        println(io, "machine: ", MACHINE, "  device: ", DEVICE, "  float: ", F)
        println(io, "julia: ", VERSION, "  threads: ", Threads.nthreads(),
            "  BLAS threads: ", BLAS.get_num_threads())
        println(io, "cpu: ", Sys.cpu_info()[1].model, " (",
            Sys.CPU_THREADS, " logical)")
        DEVICE == "metal" && println(io, "gpu: ", Metal.current_device())
        DEVICE == "cuda" && println(io, "gpu: ", CUDA.name(CUDA.device()))
        for p in ["ComposableRecurrences", "Enzyme", "Mooncake", "Reactant",
                "ForwardDiff", "KernelAbstractions", "GPUArrays", "Metal",
                "CUDA"]
            haskey(deps, p) && println(io, p, ": ", deps[p])
        end
    end
end

tag = "$MACHINE-$DEVICE"
write_versions(joinpath(@__DIR__, "versions-$tag.txt"))
CSV.write(joinpath(@__DIR__, "checks-$tag.csv"), check_gradients())
CSV.write(joinpath(@__DIR__, "results-$tag.csv"), run_all())
