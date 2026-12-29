# Fit the Wren model with NUTS, four chains, with EpiNow2's sampler settings,
# and summarise it as the EpiNow2 baseline does.
#
#   julia -t 4 --project=. fit.jl enzyme           # CPU, a chain per thread
#   julia -t 4 --project=. fit.jl reactant         # Reactant on the CPU
#   julia -t 1 --project=. fit.jl reactant gpu     # on a CUDA machine
#   WREN_RT=rw7 julia -t 4 --project=. fit.jl      # a weekly random walk
#
# `WREN_RT` picks the Rt model: `gp`, EpiNow2's default Gaussian process
# (the default), or the ComposableTimeSeries random walks that can replace
# it, `rw1` (daily) and `rw7` (weekly). The daily walk runs 1000 warmup
# and 2000 kept draws per chain, as its EpiNow2 fit does. Writes
# timeseries, parameters, diagnostics, timing, per-chain timing, draws and
# versions files, suffixed by the device and backend, to `results-wren/`
# for the Gaussian process and `results-rw1/` or `results-rw7/` for the
# random walks. The sampler runs on the model optimised by WrenOpt. The
# sampler settings are in `sampling.jl`. The wall time leaves out
# preparing the gradient, which has its own column (`timing.jl`). A short
# run comes first and prints its speed. `WREN_SEED=s` seeds the sampler with
# `s` in place of 1, and adds `-s<s>`. Each chain starts from the values
# EpiNow2 started that chain from. The timing file has the machine's load
# average as the timed run starts.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "versions.jl"))
include(joinpath(@__DIR__, "timing.jl"))
include(joinpath(@__DIR__, "stan.jl"))
include(joinpath(@__DIR__, "sampling.jl"))
using Enzyme, Random, WrenOpt
using LinearAlgebra: BLAS

const BACKEND = isempty(ARGS) ? "enzyme" : ARGS[1]
const DEVICE = length(ARGS) < 2 ? "cpu" : ARGS[2]
DEVICE == "gpu" && BACKEND != "reactant" &&
    error("Enzyme runs on the CPU only; use `reactant gpu`")
const RT = get(ENV, "WREN_RT", "gp")
RT in ("gp", "rw1", "rw7") || error("WREN_RT is gp, rw1 or rw7, not $RT")
const DAILY = RT == "rw1"
const ITERATIONS = parse(Int,
    get(ENV, "WREN_ITERATIONS", DAILY ? "2000" : "500"))
const SEED = parse(Int, get(ENV, "WREN_SEED", "1"))
const RUN = "$DEVICE-$BACKEND" * (SEED == 1 ? "" : "-s$SEED")
BLAS.set_num_threads(1)

if BACKEND == "reactant"
    @eval using Reactant
    Reactant.set_default_backend(DEVICE)
    adtype = AutoReactant(DEFAULT_AD)
else
    adtype = DEFAULT_AD
end
data = epinow2_data()
rt_models = (;
    gp = gp_log_R(data.priors.rt, data.gp, 1),
    rw1 = random_walk_log_R(data.priors.rt, 1, data.days, 1),
    rw7 = random_walk_log_R(data.priors.rt, 7, data.days, 1),
)
model = epinow2(data; rt_model = rt_models[Symbol(RT)])
# WrenOpt precomputes what it can from the data and fixed inputs, with the
# same log density and parameters.
fast = optimize_model(model)

# Stan's 1000 warmup iterations for the daily walk are windows of 75, then
# 25, 50, 100, 200 and 500, then 50. DynamicHMC's doubling windows cannot
# stretch the last one, so here they are 25 to 400 with a final step size
# stage of 150, also 1000 in all.
stages = ITERATIONS < 500 ? short_warmup() :
    DAILY ? warmup(; doubling_stages = 5, terminating_steps = 150) : warmup()

# `nuts` takes one source of starting values for all chains. This one hands
# each chain the next set, and Wren prepares the model from prior draws.
struct ChainStarts{I} <: WrenCore.AbstractLatentSource
    starts::I
end
ChainStarts(starts::Vector) = ChainStarts(Iterators.Stateful(starts))
WrenCore.get_latent(::ChainStarts, args...) =
    WrenCore.get_latent(FromPrior(), args...)
WrenCore.scope(::ChainStarts, vn) = FromPrior()
WrenCore.vector_parameters(vm::VecModel, source::ChainStarts) =
    vector_parameters(vm, FromValues(popfirst!(source.starts)))
starts = stan_starts(RT == "gp" ? joinpath(DATA_DIR, "stan_inits.json") :
    joinpath(@__DIR__, "epinow2", "results-$RT", "stan_inits.json"), data)

# A short run first compiles Wren's and DynamicHMC's own code.
report_speed(timed_nuts(Xoshiro(0), fast, 20, 1; algorithm, adtype,
    init = ChainStarts(starts), warmup_stages = short_warmup()))
load = first(Sys.loadavg())
(; chain, prepare_s, wall_s, recorder) = timed_nuts(Xoshiro(SEED), fast,
    ITERATIONS, 4; algorithm, adtype, warmup_stages = stages,
    init = ChainStarts(starts))

# Enzyme can't compile the gradient on Julia 1.13 once DataFrames is loaded
# (EnzymeAD/Enzyme.jl#4341), so it is loaded after the fit.
using DataFrames

# == Summaries ==

# The parameters under EpiNow2's Stan names, so the two fits line up.
pick(vn, i = 1) = draw_array(chain, vn)[:, :, i]
weights = draw_array(chain, @vn(dow.weight))
simplex = weights ./ sum(weights; dims = 3)
R = draw_array(chain, @vn(Rt))
# The Rt model's parameters: the Gaussian process's magnitude, length scale
# and basis coefficients, or a random walk's step sd and steps.
state(name, vn) = ["$name[$i]" => pick(vn, i)
    for i in 1:size(draw_array(chain, vn), 3)]
rt_scalars = RT == "gp" ? [
    "params[5]" => pick(@vn(rt.α)),
    "params[6]" => pick(@vn(rt.ρ)),
    state("state_gp_eta", @vn(rt.η))...,
] : [
    "params[5]" => pick(@vn(rt.step_sd)),
    state("state_rw_steps", @vn(rt.steps))...,
]
scalars = [
    "R[1]" => R[:, :, 1],
    "params[2]" => pick(@vn(fraction_observed)),
    "params[3]" => pick(@vn(obs.dispersion)),
    "params[4]" => pick(@vn(population)),
    "initial_infections[1]" => pick(@vn(seed.log_I0)),
    ["delay_params[$i]" => pick(vn) for (i, vn) in enumerate((
        @vn(gt.gt.a), @vn(gt.gt.b), @vn(delay.inc.a), @vn(delay.inc.b),
        @vn(delay.rep.a), @vn(delay.rep.b), @vn(trunc.trunc.a),
        @vn(trunc.trunc.b)))]...,
    ["day_of_week_simplex[$i]" => simplex[:, :, i] for i in 1:7]...,
    rt_scalars...,
]
parameters = DataFrame([summarise(n, x) for (n, x) in scalars])
# Every draw of those parameters, one row each, for pairs plots against
# EpiNow2's `draws.csv.gz`.
draws = DataFrame([(; chain = j, iteration = i, parameter = n,
    value = x[i, j]) for (n, x) in scalars for j in axes(x, 2)
    for i in axes(x, 1)])
R_summary = DataFrame([summarise("R[$t]", R[:, :, t]) for t in axes(R, 3)])

# Reported cases drawn from the expected reports before truncation, as
# EpiNow2's `imputed_reports`.
function imputed_reports(chain; rng = Xoshiro(2))
    μ = draw_array(chain, @vn(expected_reports))
    φ = inv.(pick(@vn(obs.dispersion)) .^ 2)
    return [rand(rng, Distributions.NegativeBinomial(φ[i, j],
        φ[i, j] / (φ[i, j] + μ[i, j, t])))
        for i in axes(μ, 1), j in axes(μ, 2), t in axes(μ, 3)]
end

# Posterior predictive cases, as reported by the last day: the fitted model
# without its data, simulated at each posterior draw.
predictive = simulate(decondition(model, @vn(obs.cases)), chain;
    rng = Xoshiro(3))

dates = data.dates
seed_dates = dates[1] .- Day.(data.seeding_time:-1:1)
series = [
    ("R", R, dates),
    ("infections", draw_array(chain, @vn(latent_infections)),
        vcat(seed_dates, dates)),
    ("r", draw_array(chain, @vn(growth_rate)), dates[2:end]),
    ("reports", draw_array(chain, @vn(expected_reports)), dates),
    ("obs_reports", draw_array(chain, @vn(expected_observed)), dates),
    ("imputed_reports", Float64.(imputed_reports(chain)), dates),
    ("predicted_cases", draw_array(predictive, @vn(obs.cases)), dates),
]
confirm = Dict(zip(dates, vec(data.cases)))
timeseries = DataFrame([(; date = d[t], variable = v,
    mean = mean(x[:, :, t]), quantiles(x[:, :, t])...,
    confirm = get(confirm, d[t], missing))
    for (v, x, d) in series for t in eachindex(d)])
rename!(timeseries, :q50 => :median)

# == Sampler diagnostics and timing ==

diagnostics = sampler_diagnostics(chain)

# Each chain's warmup and sampling in seconds, as in EpiNow2's
# `timing_chains.csv`.
function chain_times(recorder)
    phases = closed_phases(recorder)
    return DataFrame([begin
        own = [p for (c, p) in phases if c == j]
        sampling = only(filter(p -> p.name == "Sampling", own))
        start = minimum(p.opened for p in own)
        (; chain_id = j, warmup = (sampling.opened - start) / 1e9,
            sampling = (sampling.closed - sampling.opened) / 1e9,
            total = (sampling.closed - start) / 1e9)
    end for j in sort(unique(first.(phases)))])
end
timing_chains = chain_times(recorder)

min_ess_R = minimum(R_summary.ess_bulk)
min_ess_all = min(min_ess_R, minimum(parameters.ess_bulk))
timing = DataFrame(; rt = RT, backend = BACKEND, device = DEVICE,
    threads = Threads.nthreads(), chains = 4, draws_per_chain = ITERATIONS,
    prepare_s, wall_time_s = wall_s,
    total_draws = 4 * ITERATIONS, min_ess_bulk_R = min_ess_R,
    min_ess_bulk_all = min_ess_all, ess_per_s_R_wall = min_ess_R / wall_s,
    ess_per_s_all_wall = min_ess_all / wall_s, load)

out = joinpath(@__DIR__, RT == "gp" ? "results-wren" : "results-$RT")
mkpath(out)
for (name, df) in ("timeseries" => timeseries, "parameters" => parameters,
        "parameters-R" => R_summary, "diagnostics" => diagnostics,
        "timing" => timing, "timing_chains" => timing_chains)
    CSV.write(joinpath(out, "$name-$RUN.csv"), df)
end
CSV.write(joinpath(out, "draws-$RUN.csv.gz"), draws; compress = true)
write_versions(joinpath(out, "versions-$RUN.txt");
    devices = BACKEND == "reactant" ?
        Reactant.XLA.device_kind.(Reactant.devices()) : ())
show(timing; allcols = true)
println()
show(diagnostics; allcols = true)
println()
