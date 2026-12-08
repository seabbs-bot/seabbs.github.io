# Time the log likelihood of example.jl and its gradient over a range of
# strata, for each backend on one device, and write
# results-<machine>.csv, checks-<machine>.csv and versions-<machine>.txt.
#
#   julia -t 1 --project=. run.jl <machine> cpu
#   julia -t 1 --project=. run.jl <machine> gpu
#
# The CPU runs in Float64 and the GPU in Float32.
include(joinpath(@__DIR__, "example.jl"))
using ComposableRecurrences: convert_floats
using ADTypes: AutoEnzyme, AutoForwardDiff, AutoMooncake
using DifferentiationInterface: Constant, prepare_gradient, gradient
import Enzyme
using Enzyme: Reverse, Const
using ForwardDiff, Mooncake
using Reactant, KernelAbstractions, CUDA, Adapt, Functors
using CSV, DataFrames, Pkg

const MACHINE = ARGS[1]
const DEVICE = ARGS[2]
const DAYS = 150
const STRATA = [1, 10, 100, 1_000, 10_000, 100_000]
const GPU = DEVICE == "gpu"
GPU && (CUDA.functional() || error("no functional CUDA GPU"))
GPU && CUDA.allowscalar(false)
# Reactant picks a GPU when it finds one, so set the device.
Reactant.set_default_backend(GPU ? "gpu" : "cpu")

# Arrays on the device: Float64 on the CPU, Float32 CuArrays on the GPU.
F = GPU ? Float32 : Float64
to_device(x::AbstractArray) = GPU ? CuArray(F.(x)) : F.(x)
to_device(op) = GPU ? adapt(CuArray, convert_floats(F, op)) : op
function on_device(logR, m, data)
    md = (;
        renewal = to_device(m.renewal), delay = to_device(m.delay),
        seed = to_device(m.seed), gain = F(m.gain),
    )
    return to_device(zero(logR)), md, to_device(data)
end

sync(y) = (GPU && CUDA.synchronize(); y)

# Minimum time over runs after a warm-up: at least 3, up to 2 s or 50 runs.
function best_time(f, sync)
    sync(f())
    best, total, n = Inf, 0.0, 0
    while n < 3 || (total < 2 && n < 50)
        t0 = time_ns()
        sync(f())
        dt = (time_ns() - t0) / 1.0e9
        best, total, n = min(best, dt), total + dt, n + 1
    end
    return best
end

const DI_BACKENDS = [
    "Mooncake" => AutoMooncake(; config = nothing),
    # On CuArrays Enzyme needs runtime activity, as in the package's tests.
    "Enzyme" => AutoEnzyme(;
        mode = GPU ? Enzyme.set_runtime_activity(Reverse) : Reverse,
        function_annotation = Const,
    ),
]

grad(x, m, data) =
    Enzyme.gradient(Reverse, loglik, x, Const(m), Const(data))[1]

# Each entry is a backend name and a function of (x, m, data) that returns
# the forward and gradient closures, after any compilation.
function backends()
    out = Pair{String, Function}[]
    push!(
        out, "Julia" => (x, m, d) -> (() -> loglik(x, m, d), nothing)
    )
    for (name, b) in DI_BACKENDS
        push!(
            out, name => (x, m, d) -> begin
                prep = prepare_gradient(loglik, b, x, Constant(m), Constant(d))
                g = () -> gradient(loglik, prep, b, x, Constant(m), Constant(d))
                (nothing, g)
            end
        )
    end
    push!(
        out, "Reactant" => (x, m, d) -> begin
            xr, mr, dr = Reactant.to_rarray.((x, m, d))
            # Raising turns the strata kernel into array operations, which
            # the gradient needs and which also speeds up the forward pass.
            fr = Reactant.@compile raise = true raise_first = true loglik(
                xr, mr, dr
            )
            gr = Reactant.@compile raise = true raise_first = true grad(
                xr, mr, dr
            )
            synced(y) = (Reactant.synchronize(y); y)
            (() -> synced(fr(xr, mr, dr)), () -> synced(gr(xr, mr, dr)))
        end
    )
    return out
end

short(e) = first(replace(first(split(sprint(showerror, e), '\n')), ',' => ';'), 200)

function check_gradients()
    logR, m, data = simulate(10, DAYS)
    x0 = zero(logR)
    ref = ForwardDiff.gradient(x -> loglik(x, m, data), x0)
    x, md, dd = on_device(logR, m, data)
    eltype(expected_reports(x, md)) == F || error("run is not in $F")
    rows = []
    for (name, make) in backends()
        name == "Julia" && continue
        err = try
            g = make(x, md, dd)[2]()
            maximum(abs.(Array(g) .- ref)) / maximum(abs.(ref))
        catch e
            println("check $name failed: ", short(e))
            NaN
        end
        println("check $name: max rel err vs ForwardDiff = $err")
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            strata = 10, days = DAYS, max_rel_err = err))
    end
    return DataFrame(rows)
end

function run_all()
    rows = []
    record(name, task, S, t, note = "") = begin
        println(rpad(name, 10), rpad(task, 10), lpad(S, 7), "  ", t, " ", note)
        flush(stdout)
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            task, strata = S, days = DAYS, seconds = t, note))
    end
    for (name, make) in backends(), S in STRATA
        x, md, dd = on_device(simulate(S, DAYS)...)
        fwd, grd = try
            make(x, md, dd)
        catch e
            record(name, "setup", S, NaN, short(e))
            continue
        end
        for (task, f) in (("forward", fwd), ("gradient", grd))
            f === nothing && continue
            t, note = try
                best_time(f, sync), ""
            catch e
                NaN, short(e)
            end
            record(name, task, S, t, note)
        end
    end
    return DataFrame(rows)
end

function write_versions(path)
    deps = Dict(p.name => p.version for p in values(Pkg.dependencies()))
    open(path, "w") do io
        println(io, "machine: ", MACHINE, "  device: ", DEVICE)
        println(io, "julia: ", VERSION, "  threads: ", Threads.nthreads())
        println(io, "cpu: ", Sys.cpu_info()[1].model, " (",
            Sys.CPU_THREADS, " logical)")
        GPU && println(io, "gpu: ", CUDA.name(CUDA.device()),
            "  CUDA runtime ", CUDA.runtime_version())
        println(io, "float: ", F)
        for p in ["ComposableRecurrences", "Enzyme", "Mooncake", "Reactant",
                "DifferentiationInterface", "ForwardDiff", "CUDA",
                "KernelAbstractions"]
            println(io, p, ": ", deps[p])
        end
    end
end

tag = "$MACHINE-$DEVICE"
write_versions(joinpath(@__DIR__, "versions-$tag.txt"))
CSV.write(joinpath(@__DIR__, "checks-$tag.csv"), check_gradients())
CSV.write(joinpath(@__DIR__, "results-$tag.csv"), run_all())
