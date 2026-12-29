# Fit the multi-location model to simulated data with NUTS, with EpiNow2's
# sampler settings (four chains, 500 warmup and 500 kept draws each, a
# target acceptance of 0.9, a maximum tree depth of 12), and compare the
# posterior with the truth.
#
#   julia -t 4 --project=. multi-fit.jl enzyme
#   julia -t 4 --project=. multi-fit.jl reactant
#   julia -t 1 --project=. multi-fit.jl reactant gpu      # on a CUDA machine
#
# `MULTI_LOCATIONS` sets the number of locations (default 10) and
# `WREN_ITERATIONS` the draws per chain (default 500). `WREN_SEED=s` seeds
# the sampler with `s` in place of 1, and adds `-s<s>`. Writes parameters,
# Rt, recovery, diagnostics, timing and versions files to `results-multi/`,
# suffixed by locations, device and backend. The wall time leaves out
# preparing the gradient, which has its own column (`timing.jl`). A short
# run comes first and prints its speed.
include(joinpath(@__DIR__, "multi-simulate.jl"))
include(joinpath(@__DIR__, "versions.jl"))
include(joinpath(@__DIR__, "timing.jl"))
include(joinpath(@__DIR__, "sampling.jl"))
using Enzyme
using LinearAlgebra: BLAS

const BACKEND = isempty(ARGS) ? "enzyme" : ARGS[1]
const DEVICE = length(ARGS) < 2 ? "cpu" : ARGS[2]
const S = parse(Int, get(ENV, "MULTI_LOCATIONS", "10"))
const ITERATIONS = parse(Int, get(ENV, "WREN_ITERATIONS", "500"))
const SEED = parse(Int, get(ENV, "WREN_SEED", "1"))
BLAS.set_num_threads(1)

if BACKEND == "reactant"
    # Raised KernelAbstractions loops, for 32 or more locations.
    include(joinpath(@__DIR__, "reactant-raise.jl"))
    Reactant.set_default_backend(DEVICE)
    adtype = AutoReactant(DEFAULT_AD)
else
    DEVICE == "cpu" || error("Enzyme runs on the CPU only")
    adtype = DEFAULT_AD
end
(; data, truth, tracked) = simulate_locations(S)
model = epinow2_multi(data)

# A short run first compiles Wren's and DynamicHMC's own code. Each chain
# starts from a prior draw, as EpiNow2 has no fit to start from.
report_speed(timed_nuts(Xoshiro(0), model, 20, 1; algorithm, adtype,
    warmup_stages = short_warmup()))
load = first(Sys.loadavg())
(; chain, prepare_s, wall_s) = timed_nuts(Xoshiro(SEED), model,
    ITERATIONS, 4; algorithm, adtype,
    warmup_stages = ITERATIONS < 500 ? short_warmup() : warmup())

# Enzyme can't compile the gradient on Julia 1.13 once DataFrames is loaded
# (EnzymeAD/Enzyme.jl#4341), so it is loaded after the fit.
using DataFrames

# == Summaries ==

function summarise(name, x, truth)
    s = summarise(name, x)
    return (; s..., truth, covered_90 = s.q5 <= truth <= s.q95)
end

pick(vn, i = 1) = draw_array(chain, vn)[:, :, i]
shared = [
    ("m", @vn(mix.m)), ("α", @vn(rt.α)), ("ρ", @vn(rt.ρ)),
    ("dispersion", @vn(obs.dispersion)),
]
per_location = [
    ("fraction_observed", @vn(fraction_observed)),
    ("relative_population", @vn(relative_population)),
    ("log_R_mean", @vn(rt.level.log_R_mean)), ("log_I0", @vn(seed.log_I0)),
]
parameters = DataFrame(vcat(
    [summarise(n, pick(vn), truth[vn]) for (n, vn) in shared],
    [summarise("$n[$i]", pick(vn, i), truth[vn][i])
        for (n, vn) in per_location for i in 1:S],
))

# Rt by location and day, against the truth. Draws flatten strata × days
# column first, so element (s, t) is at s + S (t - 1).
R = draw_array(chain, @vn(Rt))
days = size(tracked[:Rt], 2)
R_summary = DataFrame([merge((; location = s, date = data.dates[t]),
    summarise("R[$s,$t]", R[:, :, s + S * (t - 1)], tracked[:Rt][s, t]))
    for s in 1:S for t in 1:days])

# Recovery in one table: coverage of the 90% intervals and the mean
# absolute error of the posterior median, for Rt and each parameter group.
group(name) = first(split(name, "["))
recovery = vcat(
    combine(groupby(transform(parameters, :variable => ByRow(group) =>
        :group), :group), :covered_90 => mean => :coverage_90,
        [:q50, :truth] => ((a, b) -> mean(abs.(a .- b))) => :mean_abs_error,
        :ess_bulk => minimum => :min_ess_bulk, :rhat => maximum => :max_rhat),
    DataFrame(; group = "Rt", coverage_90 = mean(R_summary.covered_90),
        mean_abs_error = mean(abs.(R_summary.q50 .- R_summary.truth)),
        min_ess_bulk = minimum(R_summary.ess_bulk),
        max_rhat = maximum(R_summary.rhat)),
)

# == Sampler diagnostics and timing ==

diagnostics = sampler_diagnostics(chain)

min_ess_R = minimum(R_summary.ess_bulk)
min_ess_all = min(min_ess_R, minimum(parameters.ess_bulk))
timing = DataFrame(; backend = BACKEND, device = DEVICE, locations = S,
    threads = Threads.nthreads(), chains = 4, draws_per_chain = ITERATIONS,
    prepare_s, wall_time_s = wall_s, total_draws = 4 * ITERATIONS,
    min_ess_bulk_R = min_ess_R, min_ess_bulk_all = min_ess_all,
    ess_per_s_R_wall = min_ess_R / wall_s,
    ess_per_s_all_wall = min_ess_all / wall_s, load)

out = joinpath(@__DIR__, "results-multi")
mkpath(out)
suffix = "S$S-$DEVICE-$BACKEND" * (SEED == 1 ? "" : "-s$SEED")
for (name, df) in ("parameters" => parameters, "parameters-R" => R_summary,
        "recovery" => recovery, "diagnostics" => diagnostics,
        "timing" => timing)
    CSV.write(joinpath(out, "$name-$suffix.csv"), df)
end
write_versions(joinpath(out, "versions-$suffix.txt");
    devices = BACKEND == "reactant" ?
        Reactant.XLA.device_kind.(Reactant.devices()) : ())
show(timing; allcols = true)
println()
show(diagnostics; allcols = true)
println()
show(recovery; allcols = true)
println()
show(parameters[parameters.variable .∈ Ref(["m", "α", "ρ", "dispersion"]),
    :]; allcols = true)
println()
