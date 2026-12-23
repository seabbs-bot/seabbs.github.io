# Time the multi-location model's log density and its gradient as the
# number of locations grows.
#
#   julia -t 1 --project=. multi-bench.jl                  # Enzyme and Reactant, CPU
#   julia -t 1 --project=. multi-bench.jl enzyme cpu
#   julia -t 1 --project=. multi-bench.jl reactant gpu     # on a CUDA machine
#
# A third argument sets the numbers of locations, comma separated
# (default 1,10,100,1000,3000). Each case, a backend, seeding and number of
# locations, runs in its own process, one after another, and is stopped after
# `BENCH_LIMIT` minutes (default 10), which covers compiling it. Each is a row
# of `results-multi/bench-DEVICE.csv`, with the reason in `error` if it failed
# or ran out of time, and replaces any earlier row for the same case. The
# seed `coupled` to the mixing runs up to 1000 locations, as its `growth`
# costs S³; the `independent` seed runs from 100. With one location the two
# are the same model.
#
# The data for each number of locations are simulated from the model with
# fixed seeds (`simulate_locations`), and the model is timed at the true
# values. Each time is the fastest of repeated calls after compilation, from
# `Wren.benchmark_model` (`@bmodel`). `load` is the machine's load average as
# the case's process starts.
using CSV, DataFrames

const CASE = !isempty(ARGS) && ARGS[1] == "case"
const RUN_ARGS = CASE ? ARGS[2:end] : ARGS
const BACKENDS = isempty(RUN_ARGS) || RUN_ARGS[1] == "all" ?
    ["enzyme", "reactant"] : [RUN_ARGS[1]]
const DEVICE = length(RUN_ARGS) < 2 ? "cpu" : RUN_ARGS[2]
const SIZES = length(RUN_ARGS) < 3 ? [1, 10, 100, 1000, 3000] :
    parse.(Int, split(RUN_ARGS[3], ","))
const LIMIT = 60 * parse(Float64, get(ENV, "BENCH_LIMIT", "10"))
DEVICE == "gpu" && "enzyme" in BACKENDS &&
    error("Enzyme runs on the CPU only; use `reactant gpu`")
results(name) = joinpath(@__DIR__, "results-multi", name)

if CASE
    include(joinpath(@__DIR__, "multi-simulate.jl"))
    include(joinpath(@__DIR__, "versions.jl"))
    # Raised KernelAbstractions loops, for 32 or more locations.
    include(joinpath(@__DIR__, "reactant-raise.jl"))
    using LinearAlgebra: BLAS
end

# Time one case and write its row to `file`.
function time_case(backend, seed, S, file)
    BLAS.set_num_threads(1)
    Reactant.set_default_backend(DEVICE)
    seed_coupling = (; coupled = identity, independent)[Symbol(seed)]
    adtype = backend == "reactant" ? AutoReactant(DEFAULT_AD) : DEFAULT_AD
    (; data, truth) = simulate_locations(S; seed_coupling)
    model = epinow2_multi(data; seed_coupling)
    b = benchmark_model(model, adtype; latent_source = FromValues(truth),
        seconds = 5)
    parameters = length(vector_parameters(VecModel(model, nothing),
        FromValues(truth)))
    CSV.write(file, DataFrame(; parameters, lp_ms = b.lp_bench.time * 1e3,
        lp_and_grad_ms = b.lp_and_grad_bench.time * 1e3))
    write_versions(results("versions-bench-$DEVICE.txt");
        devices = Reactant.XLA.device_kind.(Reactant.devices()))
end

# Run one case in a process of its own and return its row.
function run_case(backend, seed, S)
    load = first(Sys.loadavg())
    t0 = time()
    mktempdir() do dir
        file, log = joinpath(dir, "row.csv"), joinpath(dir, "log.txt")
        command = `$(Base.julia_cmd()) --project=$(Base.active_project())
            $(@__FILE__) case $backend $DEVICE $S $seed $file`
        process = run(pipeline(ignorestatus(command); stdout = log,
            stderr = log); wait = false)
        late = timedwait(() -> process_exited(process), LIMIT) == :timed_out
        late && kill(process, Base.SIGKILL)
        wait(process)
        times = isfile(file) ? NamedTuple(only(eachrow(CSV.read(file,
            DataFrame)))) : (; parameters = 0, lp_ms = NaN,
            lp_and_grad_ms = NaN)
        reason = isfile(file) ? "" :
            late ? "timed out after $(LIMIT / 60) minutes" :
            error_reason(read(log, String))
        return (; backend, device = DEVICE, seed, locations = S, times...,
            setup_s = time() - t0, load, error = reason)
    end
end
# The last line of the error in a log, just before its trace, as a Reactant
# error can start with the whole program.
function error_reason(log)
    lines = split(log, "\n"; keepempty = false)
    k = findfirst(startswith("Stacktrace"), lines)
    isnothing(k) && return "the process stopped with no error message"
    return first(lines[k - 1], 300)
end

if CASE
    time_case(BACKENDS[1], RUN_ARGS[4], SIZES[1], RUN_ARGS[5])
else
    out = results("bench-$DEVICE.csv")
    for S in SIZES, seed in ("coupled", "independent"), backend in BACKENDS
        (seed == "coupled" ? S <= 1000 : S >= 100) || continue
        row = run_case(backend, seed, S)
        println(row)
        # Files from before each case had a load are from an older model.
        old = isfile(out) ? CSV.read(out, DataFrame) : DataFrame()
        hasproperty(old, :load) || (old = DataFrame())
        isempty(old) || filter!(r -> (r.backend, r.seed, r.locations) !=
            (backend, seed, S), old)
        CSV.write(out, vcat(old, DataFrame([row]); cols = :union))
    end
end
