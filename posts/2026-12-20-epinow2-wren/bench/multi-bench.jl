# Time the multi-location model's log density and its gradient as the
# number of locations grows.
#
#   julia -t 1 --project=. multi-bench.jl                  # Enzyme and Reactant, CPU
#   julia -t 1 --project=. multi-bench.jl enzyme cpu
#   julia -t 1 --project=. multi-bench.jl reactant gpu     # on a CUDA machine
#
# A third argument sets the numbers of locations, comma separated
# (default 1,10,100,1000,3000). Writes `results-multi/bench-DEVICE.csv`, a
# row per backend and number of locations, appending as each finishes.
#
# The data for each number of locations are simulated from the model with
# fixed seeds (`simulate_locations`), and the model is timed at the true
# values. Each time is the fastest of repeated calls after compilation, from
# `Wren.benchmark_model` (`@bmodel`). Reactant takes the closed-form delays.
include(joinpath(@__DIR__, "multi-simulate.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
using Enzyme, Reactant
using LinearAlgebra: BLAS

const BACKENDS = length(ARGS) < 1 || ARGS[1] == "all" ?
    ["enzyme", "reactant"] : [ARGS[1]]
const DEVICE = length(ARGS) < 2 ? "cpu" : ARGS[2]
const SIZES = length(ARGS) < 3 ? [1, 10, 100, 1000, 3000] :
    parse.(Int, split(ARGS[3], ","))
DEVICE == "gpu" && "enzyme" in BACKENDS &&
    error("Enzyme runs on the CPU only; use `reactant gpu`")
BLAS.set_num_threads(1)
Reactant.set_default_backend(DEVICE)

const CLOSED = (; gamma = censored_gamma_by_rate, lognormal = censored_lognormal)
out = joinpath(@__DIR__, "results-multi", "bench-$DEVICE.csv")
mkpath(dirname(out))
isfile(out) && rm(out)

for S in SIZES, backend in BACKENDS
    t0 = time()
    row = try
        # Speed: CensoredDistributions on Enzyme, closed forms on Reactant.
        (; data, truth) = backend == "reactant" ?
            simulate_locations(S; families = CLOSED) : simulate_locations(S)
        adtype = backend == "reactant" ? AutoReactant(DEFAULT_AD) : DEFAULT_AD
        b = benchmark_model(epinow2_multi(data), adtype;
            latent_source = FromValues(truth), seconds = 5)
        (; backend, device = DEVICE, locations = S,
            # Per location: log R1, the steps, log I0 and the fraction
            # observed. Shared: 18 (delays 8, day of week 7, step size,
            # overdispersion, mixing share).
            parameters = (size(data.knot_to_day, 1) + 3) * S + 18,
            lp_ms = b.lp_bench.time * 1e3,
            lp_and_grad_ms = b.lp_and_grad_bench.time * 1e3,
            setup_s = time() - t0, error = "")
    catch e
        msg = first(sprint(showerror, e), 300)
        @warn "$backend with $S locations failed" msg
        (; backend, device = DEVICE, locations = S, parameters = 0,
            lp_ms = NaN, lp_and_grad_ms = NaN, setup_s = time() - t0,
            error = msg)
    end
    CSV.write(out, DataFrame([row]); append = isfile(out))
    println(row)
    GC.gc()
end
