# Time the log likelihood of example.jl and its gradient over a range of
# strata on one device, and write results-, checks- and versions-<tag> files.
#
#   julia -t 1 --project=. run.jl <machine> <device>
#
# `device` is `cpu64` or `cpu32` (CPU in Float64 or Float32), `metal` (Apple
# GPU, Float32) or `cuda` (NVIDIA GPU, Float32).
include(joinpath(@__DIR__, "simulate.jl"))
using ComposableRecurrences: convert_floats
import Enzyme, ForwardDiff, Mooncake
using KernelAbstractions, Adapt, Functors
using CSV, DataFrames, Pkg

const MACHINE, DEVICE = ARGS[1], ARGS[2]
const DAYS = 100
const STRATA = [1, 3, 10, 30, 100, 300, 1_000, 3_000]
const F = DEVICE == "cpu64" ? Float64 : Float32

DEVICE == "metal" && @eval using Metal
DEVICE == "cuda" && @eval using CUDA
const Dev = DEVICE == "metal" ? MtlArray : DEVICE == "cuda" ? CuArray : nothing
to_device(x) = Dev === nothing ? convert_floats(F, x) :
    adapt(Dev, convert_floats(F, x))
sync() = DEVICE == "metal" ? Metal.synchronize() :
    DEVICE == "cuda" ? CUDA.synchronize() : nothing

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

# The gradient of `loglik` in θ = (ϵ, φ) from each backend, after any
# preparation. On a GPU Enzyme needs runtime activity.
enzyme_mode = Dev === nothing ? Enzyme.Reverse :
    Enzyme.set_runtime_activity(Enzyme.Reverse)
function enzyme(θ, m, n)
    return () -> Enzyme.gradient(
        enzyme_mode, loglik, θ, Enzyme.Const(m), Enzyme.Const(n)
    )[1]
end
function mooncake(θ, m, n)
    cache = Mooncake.prepare_gradient_cache(loglik, θ, m, n)
    return () -> Mooncake.value_and_gradient!!(cache, loglik, θ, m, n)[2][2]
end

# Backends that do not run on a device, and why.
const SKIP = Dict(
    "metal" => Dict(
        "Enzyme" => "aborts Julia: Enzyme assertion on Metal's objc_msgSend",
        "Mooncake" => "no tangent type for Metal buffers (no Mooncake Metal ext)",
    ),
)
skipped(name) = get(get(SKIP, DEVICE, Dict()), name, nothing)
const GRADIENTS = filter(p -> skipped(p.first) === nothing,
    ["Mooncake" => mooncake, "Enzyme" => enzyme])

short(e) = first(replace(first(split(sprint(showerror, e), '\n')), ',' => ';'), 200)

function check_gradients(S = 3)
    (; θ, m, n) = simulate(S, DAYS)
    flat(v) = (; ϵ = reshape(v[1:(end - 1)], S, DAYS), φ = v[end:end])
    ref = ForwardDiff.gradient(v -> loglik(flat(v), m, n), vcat(vec(θ.ϵ), θ.φ))
    θd, md, nd = to_device.((θ, m, n))
    eltype(expected_triangle(θd, md; stop = DAYS)) == F ||
        error("run is not in $F")
    rows = []
    for (name, make) in GRADIENTS
        err = try
            g = make(θd, md, nd)()
            v = vcat(vec(Array(g.ϵ)), Array(g.φ))
            maximum(abs.(v .- ref)) / maximum(abs.(ref))
        catch e
            println("check $name failed: ", short(e))
            NaN
        end
        println("check $name: max rel err vs ForwardDiff = $err")
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            strata = S, days = DAYS, max_rel_err = err))
    end
    return DataFrame(rows)
end

function run_all()
    rows = []
    record(name, task, S, t, note = "") = begin
        println(rpad(name, 10), rpad(task, 10), lpad(S, 6), "  ", t, " ", note)
        flush(stdout)
        push!(rows, (; machine = MACHINE, device = DEVICE, backend = name,
            task, strata = S, days = DAYS, seconds = t, note))
    end
    for S in STRATA
        (; θ, m, n) = simulate(S, DAYS)
        θd, md, nd = to_device.((θ, m, n))
        record("Plain Julia", "forward", S, best_time(() -> loglik(θd, md, nd)))
        for (name, make) in GRADIENTS
            t, note = try
                best_time(make(θd, md, nd)), ""
            catch e
                NaN, short(e)
            end
            record(name, "gradient", S, t, note)
        end
    end
    for (name, why) in get(SKIP, DEVICE, Dict())
        record(name, "gradient", 0, NaN, why)
    end
    return DataFrame(rows)
end

function write_versions(path)
    deps = Dict(p.name => p.version for p in values(Pkg.dependencies()))
    open(path, "w") do io
        println(io, "machine: ", MACHINE, "  device: ", DEVICE, "  float: ", F)
        println(io, "julia: ", VERSION, "  threads: ", Threads.nthreads())
        println(io, "cpu: ", Sys.cpu_info()[1].model, " (",
            Sys.CPU_THREADS, " logical)")
        DEVICE == "metal" && println(io, "gpu: ", Metal.current_device())
        DEVICE == "cuda" && println(io, "gpu: ", CUDA.name(CUDA.device()))
        for p in ["ComposableRecurrences", "Enzyme", "Mooncake",
                "ForwardDiff", "KernelAbstractions", "GPUArrays"]
            println(io, p, ": ", get(deps, p, "-"))
        end
        DEVICE == "metal" && println(io, "Metal: ", deps["Metal"])
        DEVICE == "cuda" && println(io, "CUDA: ", deps["CUDA"])
    end
end

tag = "$MACHINE-$DEVICE"
write_versions(joinpath(@__DIR__, "versions-$tag.txt"))
CSV.write(joinpath(@__DIR__, "checks-$tag.csv"), check_gradients())
CSV.write(joinpath(@__DIR__, "results-$tag.csv"), run_all())
