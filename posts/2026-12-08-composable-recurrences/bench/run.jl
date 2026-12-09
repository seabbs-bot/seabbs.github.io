# Time the log likelihood of model.jl and its gradient in the innovations
# over a range of strata on one device, and write results-, checks- and
# versions-<machine>-<device> files here.
#
#   julia -t 1 --project=. run.jl mac cpu
#
# `device` is `cpu` (Float64, including the robot-written version),
# `cpu32` or `cpu32-threaded` (Float32 forward), `metal` (Float32 forward),
# or `cuda` (Float32 forward and gradients).
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "handwritten.jl"))
using ComposableRecurrences: convert_floats, EXECUTOR, Threaded
using Base.ScopedValues: with
import Enzyme, ForwardDiff, Mooncake
using KernelAbstractions, Adapt, Functors, Reactant
using CSV, DataFrames, Pkg, Random
using LinearAlgebra: BLAS

const MACHINE, DEVICE = ARGS[1], ARGS[2]
const THREADED = DEVICE == "cpu32-threaded"
THREADED && Threads.nthreads() < 2 && error("cpu32-threaded requires julia -t N with N ≥ 2")
const DAYS = parse(Int, get(ENV, "RECURRENCES_DAYS", "100"))
const STRATA = haskey(ENV, "RECURRENCES_STRATA") ?
    parse.(Int, split(ENV["RECURRENCES_STRATA"], ',')) :
    [1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000]
DAYS > 0 && all(>(0), STRATA) || error("Days and strata must be positive")
const F = DEVICE == "cpu" ? Float64 : Float32
# Keep BLAS fixed in the Julia thread comparison. A separate CPU run can
# vary the BLAS thread count with the optional third argument.
const BLAS_THREADS = startswith(DEVICE, "cpu") && length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
BLAS.set_num_threads(BLAS_THREADS)

DEVICE == "metal" && @eval using Metal
# Reactant's kernel compiler uses CUDA.jl on both targets.
DEVICE in ("cpu", "cuda") && @eval using CUDA
Reactant.set_default_backend(DEVICE == "cuda" ? "gpu" : "cpu")
const DEVICE_ARRAY = DEVICE == "metal" ? MtlArray : DEVICE == "cuda" ? CuArray : nothing
to_device(x) = DEVICE_ARRAY !== nothing ? adapt(DEVICE_ARRAY, convert_floats(F, x)) :
    F == Float64 ? x : convert_floats(F, x)

# The model with its change-point kernels expanded to one column a day.
# A change-point kernel runs on the host only, so Reactant and the GPUs
# take this dense form, which gives the same results.
function dense(model, days)
    model.generation_interval.x isa AbstractMatrix && return model
    return build_model(merge(model, (;
        generation_interval = TimeVarying(
            kernel_columns(model.generation_interval, days)
        ),
        reporting_delay = TimeVarying(
            kernel_columns(model.reporting_delay, days), Primary()
        ),
    )))
end
sync() = DEVICE == "metal" ? Metal.synchronize() :
    DEVICE == "cuda" ? CUDA.synchronize() : nothing

# Parameters and reports simulated from the model.
function simulate(strata; days = DAYS, rng = Xoshiro(1))
    model = build_model(model_inputs(strata, days))
    params = (;
        innovations = 0.05 .* randn(rng, strata, days),
        ar_coefficient = 0.9, initial_log_R = fill(0.2, strata, 1),
    )
    # With equal initial reproduction numbers and row-stochastic contacts,
    # each stratum has the same growth history as the one-stratum model.
    single = build_model(model_inputs(1, days))
    seed = repeat(seed_infections((; initial_log_R = params.initial_log_R[1:1, :]),
        single), strata, 1)
    ar = Recurrence([params.ar_coefficient])
    reports = rand.(rng, Poisson.(run_model(params, model; ar, seed).expected))
    DEVICE == "cpu" || (model = dense(model, days))
    model = (; model..., benchmark_ar = ar, benchmark_seed = seed)
    return params, model, float.(reports)
end

function benchmark_loglik(params, model, reports)
    return loglik(params, model, reports; ar = model.benchmark_ar,
        seed = model.benchmark_seed)
end

# The log likelihood as a function of the innovations alone.
function loglik_innovations(innovations, fixed, model, reports)
    return benchmark_loglik((; fixed..., innovations), model, reports)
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
# device that returns the closure to time, after any preparation. Enzyme
# needs runtime activity for the package's recurrences in this model.
enzyme_mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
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
# Keep model data fixed unless the contact matrix exceeds the compiler's
# constant-size limit. Kernels are expanded on the host before tracing.
function needs_runtime_contacts(model)
    return length(model.contacts) * sizeof(F) > Reactant.Ops.LARGE_CONSTANT_THRESHOLD[]
end

function reactant_with_runtime_contacts(params, model, reports; gradient)
    fixed = fixed_params(params)
    template = Base.structdiff(model, (; contacts = nothing, renewal = nothing))
    f(x, contacts, reports) = loglik_innovations(
        x, fixed, build_model(merge(template, (; contacts))), reports
    )
    grad(x, contacts, reports) = Enzyme.gradient(
        Enzyme.Reverse, f, x, Enzyme.Const(contacts), Enzyme.Const(reports)
    )[1]
    traced = Reactant.to_rarray.((params.innovations, model.contacts, reports))
    compiled = if gradient
        Reactant.@compile sync = true raise = true raise_first = true grad(traced...)
    else
        Reactant.@compile sync = true raise = true raise_first = true f(traced...)
    end
    return () -> compiled(traced...)
end

function reactant(params, model, reports)
    # Reactant takes host arrays and moves them to its own device.
    model = dense(model, size(reports, 2))
    params, model, reports = convert_floats(F, adapt(Array, (params, model, reports)))
    needs_runtime_contacts(model) &&
        return reactant_with_runtime_contacts(params, model, reports; gradient = true)
    fixed = fixed_params(params)
    f(x, reports) = loglik_innovations(x, fixed, model, reports)
    grad(x, reports) = Enzyme.gradient(
        Enzyme.Reverse, f, x, Enzyme.Const(reports)
    )[1]
    traced = Reactant.to_rarray.((params.innovations, reports))
    compiled = Reactant.@compile sync = true raise = true raise_first = true grad(
        traced...
    )
    return () -> compiled(traced...)
end
function reactant_forward(params, model, reports)
    # Reactant takes host arrays and moves them to its own device.
    model = dense(model, size(reports, 2))
    params, model, reports = convert_floats(F, adapt(Array, (params, model, reports)))
    needs_runtime_contacts(model) &&
        return reactant_with_runtime_contacts(params, model, reports; gradient = false)
    fixed = fixed_params(params)
    f(x, reports) = loglik_innovations(x, fixed, model, reports)
    traced = Reactant.to_rarray.((params.innovations, reports))
    compiled = Reactant.@compile sync = true raise = true raise_first = true f(traced...)
    return () -> compiled(traced...)
end
# The robot-written loop, its robot-written gradient, and Enzyme and Mooncake
# differentiating the loop directly.
function hand(params, model, reports)
    inputs = hand_inputs(params, model, size(reports, 2); seed = model.benchmark_seed)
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
        enzyme_mode, hand_loglik, params.innovations,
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

package_forward(p, m, r) = () -> benchmark_loglik(p, m, r)

# The AR coefficient and initial history are fixed in this comparison.
# Prepare them on the host and move them with the rest of the inputs.
function prepared_forward(p, m, r)
    p, m, r = to_device.((p, m, r))
    f = package_forward(p, m, r)
    executor = THREADED ? Threaded() : nothing
    return THREADED ? () -> with(f, EXECUTOR => executor) : f
end

gpu_gradient(make) = (p, m, r) -> make(to_device.((p, m, r))...)

const TASKS = Dict(
    "cpu" => [
        ("Package", "forward") => package_forward,
        ("Mooncake", "gradient") => mooncake,
        ("Enzyme", "gradient") => enzyme,
        ("Reactant", "forward") => reactant_forward,
        ("Reactant", "gradient") => reactant,
        ("Robot-written", "forward") => hand_forward,
        ("Robot-written", "gradient") => hand_adjoint,
        # Mooncake on the robot-written loop segfaults Julia's compiler.
        ("Enzyme on robot-written", "gradient") => hand_enzyme,
    ],
    "cpu32" => [("Package", "forward") => prepared_forward],
    "cpu32-threaded" => [("Package", "forward") => prepared_forward],
    "metal" => [("Package", "forward") => prepared_forward],
    "cuda" => [
        ("Package", "forward") => prepared_forward,
        ("Mooncake", "gradient") => gpu_gradient(mooncake),
        ("Enzyme", "gradient") => gpu_gradient(enzyme),
        ("Reactant", "forward") => reactant_forward,
        ("Reactant", "gradient") => reactant,
    ],
)[DEVICE]

short(e) = first(replace(first(split(sprint(showerror, e), '\n')), ',' => ';'), 200)

# Each gradient at 3 strata against ForwardDiff on the host in Float64.
function check_gradients(strata = 3)
    params, model, reports = simulate(strata)
    @assert model.benchmark_seed ≈ seed_infections(params, model)
    if DEVICE == "cpu"
        @assert hand_forward(params, model, reports)() ≈ benchmark_loglik(params, model, reports)
    end
    fixed = fixed_params(params)
    ref = ForwardDiff.gradient(
        x -> loglik_innovations(x, fixed, model, reports), params.innovations
    )
    rows = []
    for ((name, task), make) in TASKS
        task == "gradient" || continue
        err = try
            g = make(params, model, reports)()
            sync()
            g isa Tuple && (g = g[2])
            maximum(abs.(Array(g) .- ref)) / maximum(abs.(ref))
        catch e
            e isa InterruptException && rethrow()
            println("check $name failed: ", short(e))
            NaN
        end
        println("check $name: max rel err vs ForwardDiff = $err")
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            strata, days = DAYS, max_rel_err = err))
    end
    return DataFrame(rows)
end

function check_forward()
    rows = map([3, 1000]) do strata
        data = simulate(strata)
        ref = benchmark_loglik(data...)
        actual = prepared_forward(data...)()
        sync()
        err = abs(actual - ref) / max(abs(ref), 1)
        println("check forward at $strata strata: relative error = $err")
        @assert isfinite(err) && err < 1e-4
        (; machine = MACHINE, device = DEVICE, backend = "Package",
            strata, days = DAYS, max_rel_err = err)
    end
    return DataFrame(rows)
end

function run_all(; failed = Set{String}(), path = nothing)
    rows = []
    record(name, task, strata, t, note = "") = begin
        println(rpad(name, 26), rpad(task, 10), lpad(strata, 6), "  ", t, " ",
            note)
        flush(stdout)
        row = (; machine = MACHINE, device = DEVICE, backend = name,
            task, strata, days = DAYS, seconds = t, note)
        push!(rows, row)
        path === nothing || CSV.write(path, [row]; append = length(rows) > 1)
    end
    for strata in STRATA
        data = try
            simulate(strata)
        catch e
            e isa InterruptException && rethrow()
            record("Package", "setup", strata, NaN, short(e))
            continue
        end
        for ((name, task), make) in TASKS
            # A backend that failed at a smaller size is not tried again.
            "$name $task" in failed && continue
            t, note = try
                route = name == "Reactant" && needs_runtime_contacts(data[2]) ?
                    "Contact matrix passed as a runtime input" : ""
                best_time(make(data...)), route
            catch e
                e isa InterruptException && rethrow()
                push!(failed, "$name $task")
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

if abspath(PROGRAM_FILE) == @__FILE__
    tag = "$MACHINE-$DEVICE" * (BLAS_THREADS == 1 ? "" : "-blas$BLAS_THREADS") *
        (DAYS == 100 ? "" : "-days$DAYS")
    haskey(ENV, "RECURRENCES_STRATA") && (tag *= "-strata" * join(STRATA, "-"))
    write_versions(joinpath(@__DIR__, "versions-$tag.txt"))
    checks = DEVICE == "cpu" ? check_gradients() : check_forward()
    DEVICE == "cuda" && append!(checks, check_gradients())
    CSV.write(joinpath(@__DIR__, "checks-$tag.csv"), checks)
    run_all(path = joinpath(@__DIR__, "results-$tag.csv"))
end
