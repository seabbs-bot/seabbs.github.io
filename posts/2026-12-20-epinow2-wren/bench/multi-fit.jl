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
# `WREN_ITERATIONS` the draws per chain (default 500). Writes parameters,
# Rt, recovery, diagnostics, timing and versions files to `results-multi/`,
# suffixed by locations, device and backend. The timed run follows a short
# run that compiles the model, so the wall time excludes compilation.
include(joinpath(@__DIR__, "multi-simulate.jl"))
include(joinpath(@__DIR__, "closed-form-delays.jl"))
include(joinpath(@__DIR__, "versions.jl"))
using Enzyme, DynamicHMC, FlexiChains, MCMCDiagnosticTools
using LinearAlgebra: BLAS
using Statistics: mean, std, quantile

const BACKEND = isempty(ARGS) ? "enzyme" : ARGS[1]
const DEVICE = length(ARGS) < 2 ? "cpu" : ARGS[2]
const S = parse(Int, get(ENV, "MULTI_LOCATIONS", "10"))
const ITERATIONS = parse(Int, get(ENV, "WREN_ITERATIONS", "500"))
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
# Both backends take the closed-form delays, so they fit the same model.
# Where a proposal sends a delay's rate to infinity, the closed forms give a
# log density of NaN, which NUTS rejects, while Distributions' `Gamma`
# throws and stops the run.
(; data, truth, tracked) = simulate_locations(S; families = (;
    gamma = censored_gamma_by_rate, lognormal = censored_lognormal))
model = epinow2_multi(data)

# As in `fit.jl`: Stan's 500 warmup iterations are windows of 75, 25,
# 50, 100, 200 and 50.
# The step size starts at `initial_stepsize` below, without a search.
warmup(; init_steps = 75, middle_steps = 25, doubling_stages = 4,
    terminating_steps = 50) = DynamicHMC.default_warmup_stages(;
    init_steps, middle_steps, doubling_stages, terminating_steps,
    stepsize_search = nothing,
    stepsize_adaptation = DynamicHMC.DualAveraging(; δ = 0.9))
sampler = (; algorithm = DynamicHMC.NUTS(; max_depth = 12), adtype,
    progress = false)

# Each chain starts from a prior draw, except that the initial infections
# start at their prior centres (EpiNow2 centres them on the data), the
# fraction observed at its prior centre and the mixing share at its prior
# mean, 2/7. From a prior draw the gradient is large, near 10^6, and the
# search for a first step size can fail and propose points so far out that
# a delay's masses go negative and `growth` throws, so NUTS starts from a
# small step size instead. From the prior alone, one chain in four stalled.
init = FromValues(VarNamedTuple(;
    seed = VarNamedTuple(; log_I0 = data.log_I0_mean),
    fraction_observed = fill(data.priors.fraction_observed.μ, S),
    mix = VarNamedTuple(; m = 2 / 7)), FromPrior())
sampler = (; sampler..., init, initial_stepsize = 1e-4)

compile_s = @elapsed nuts(Xoshiro(0), model, 20, 1; sampler...,
    warmup_stages = warmup(; init_steps = 20, middle_steps = 20,
        doubling_stages = 1, terminating_steps = 20))
stages = ITERATIONS < 500 ? warmup(; init_steps = 20, middle_steps = 20,
    doubling_stages = 1, terminating_steps = 20) : warmup()
wall_s = @elapsed chain = nuts(Xoshiro(1), model, ITERATIONS, 4;
    sampler..., warmup_stages = stages)

# == Summaries ==

# Draws of `vn` as iterations × chains × elements.
function draw_array(chain, vn)
    x = parent(chain[vn])
    first(x) isa Number && return reshape(Float64.(x), size(x)..., 1)
    return permutedims(stack(vec.(x)), (2, 3, 1))
end

quantiles(x) = quantile(vec(x), [0.05, 0.25, 0.5, 0.75, 0.95])

function summarise(name, x, true_value)
    q = quantiles(x)
    ess_bulk, rhat = MCMCDiagnosticTools.ess_rhat(reshape(x, size(x)..., 1))
    ess_tail = MCMCDiagnosticTools.ess(reshape(x, size(x)..., 1); kind = :tail)
    return (; variable = name, truth = true_value, mean = mean(x),
        sd = std(x), q5 = q[1], q25 = q[2], q50 = q[3], q75 = q[4],
        q95 = q[5], covered_90 = q[1] <= true_value <= q[5],
        rhat = only(rhat), ess_bulk = only(ess_bulk),
        ess_tail = only(ess_tail))
end

pick(vn, i = 1) = draw_array(chain, vn)[:, :, i]
shared = [
    ("m", @vn(mix.m)), ("step_sd", @vn(rt.step_sd)),
    ("dispersion", @vn(obs.dispersion)),
]
per_location = [
    ("fraction_observed", @vn(fraction_observed)),
    ("log_R_mean", @vn(rt.log_R_mean)), ("log_I0", @vn(seed.log_I0)),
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

stat(name) = parent(chain[FlexiChains.Extra(name)])
diagnostics = DataFrame([(;
    chain = j,
    divergences = sum(stat(:is_divergent)[:, j]),
    max_treedepth_hits = sum(stat(:is_max_depth)[:, j]),
    max_treedepth = 12, target_acceptance = 0.9,
    step_size = first(stat(:step_size)[:, j]),
    mean_tree_depth = mean(stat(:tree_depth)[:, j]),
    mean_acceptance = mean(stat(:acceptance_rate)[:, j]),
) for j in 1:4])

min_ess_R = minimum(R_summary.ess_bulk)
min_ess_all = min(min_ess_R, minimum(parameters.ess_bulk))
timing = DataFrame(; backend = BACKEND, device = DEVICE, locations = S,
    threads = Threads.nthreads(), chains = 4, draws_per_chain = ITERATIONS,
    compile_s, wall_time_s = wall_s, total_draws = 4 * ITERATIONS,
    min_ess_bulk_R = min_ess_R, min_ess_bulk_all = min_ess_all,
    ess_per_s_R_wall = min_ess_R / wall_s,
    ess_per_s_all_wall = min_ess_all / wall_s)

out = joinpath(@__DIR__, "results-multi")
mkpath(out)
suffix = "S$S-$DEVICE-$BACKEND"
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
show(parameters[parameters.variable .∈ Ref(["m", "step_sd", "dispersion"]),
    :]; allcols = true)
println()
