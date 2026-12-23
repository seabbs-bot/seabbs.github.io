# Fit time, effective sample size and sampler diagnostics for each Rt
# process (EpiNow2's default Gaussian process, then the daily and weekly
# random walks that can replace it) fitted with EpiNow2 and with Wren.
#
#   julia --project=. rt-swap-summary.jl
#
# Reads the files of every seed of each fit and writes two tables:
# `results-wren/rt-swap-seeds.csv`, a row per seed, and
# `results-wren/rt-swap-summary.csv`, the median and range over the seeds.
# Seeds that have not been run are skipped. The smallest effective sample
# size is over the same quantities for both, Rt and the parameters Wren
# samples, as EpiNow2's own also covers its log density. The chain time is
# the slowest chain's warmup and sampling, which both samplers report.
# Wren's sampler does not record the Hamiltonian energy, so it has no E-BFMI.
using CSV, DataFrames
using Statistics: mean, median

const EPINOW2 = joinpath(@__DIR__, "epinow2")

# Each Rt model with its folder ending and the folder of Wren's fits.
rt_models = [("Gaussian process", "", "results-wren"),
    ("daily random walk", "-rw1", "results-rw1"),
    ("weekly random walk", "-rw7", "results-rw7")]
seeds = ["", "-s2", "-s3", "-s4"]
read(parts...) = CSV.read(joinpath(parts...), DataFrame)
is_Rt(name) = startswith(name, "R[")

function epinow2_row(process, dir, seed)
    file(name) = read(dir, "$name.csv")
    t, d, c = only(eachrow(file("timing"))), file("diagnostics"),
        file("timing_chains")
    all_variables = file("convergence_all")
    # `params[1]` is a transform of Rt that Wren does not report.
    kept = vcat(filter(r -> is_Rt(r.variable),
            all_variables)[:, [:variable, :rhat, :ess_bulk]],
        filter(r -> r.variable != "params[1]",
            file("parameters"))[:, [:variable, :rhat, :ess_bulk]])
    return (; process, tool = "EpiNow2", seed, load = t.load,
        total_draws = t.total_draws, wall_time_s = t.wall_time_s,
        prepare_s = missing, chain_max_s = maximum(c.warmup .+ c.sampling),
        min_ess_bulk_R = t.min_ess_bulk_R,
        min_ess_bulk_all = minimum(kept.ess_bulk),
        max_rhat = maximum(kept.rhat),
        divergences = sum(d.divergences),
        max_treedepth_hits = sum(d.max_treedepth_hits),
        mean_tree_depth = mean(d.mean_treedepth),
        step_size = mean(d.mean_stepsize), ebfmi_min = minimum(d.ebfmi))
end

function wren_row(process, dir, run, seed; tool)
    file(name) = read(dir, "$name-$run.csv")
    t, d, c = only(eachrow(file("timing"))), file("diagnostics"),
        file("timing_chains")
    kept = vcat(file("parameters"), file("parameters-R"))
    return (; process, tool, seed, load = t.load,
        total_draws = t.total_draws, wall_time_s = t.wall_time_s,
        prepare_s = t.prepare_s,
        chain_max_s = maximum(c.warmup .+ c.sampling),
        min_ess_bulk_R = minimum(filter(r -> is_Rt(r.variable),
            kept).ess_bulk),
        min_ess_bulk_all = minimum(kept.ess_bulk),
        max_rhat = maximum(kept.rhat),
        divergences = sum(d.divergences),
        max_treedepth_hits = sum(d.max_treedepth_hits),
        mean_tree_depth = mean(d.mean_tree_depth),
        step_size = mean(d.step_size), ebfmi_min = missing)
end

rows = []
for (process, ending, folder) in rt_models, (seed, suffix) in enumerate(seeds)
    dir = joinpath(EPINOW2, "results$ending$suffix")
    isfile(joinpath(dir, "timing.csv")) &&
        push!(rows, epinow2_row(process, dir, seed))
    for (tool, backend) in ("Wren" => "enzyme", "Wren, Reactant" => "reactant")
        run = "cpu-$backend$suffix"
        isfile(joinpath(@__DIR__, folder, "timing-$run.csv")) || continue
        push!(rows, wren_row(process, joinpath(@__DIR__, folder), run, seed;
            tool))
    end
end
by_seed = sort!(DataFrame(rows), [:process, :tool, :seed])
by_seed.ess_per_s_R = by_seed.min_ess_bulk_R ./ by_seed.wall_time_s
by_seed.ess_per_s_all = by_seed.min_ess_bulk_all ./ by_seed.wall_time_s
CSV.write(joinpath(@__DIR__, "results-wren", "rt-swap-seeds.csv"), by_seed)

columns = [:wall_time_s, :chain_max_s, :min_ess_bulk_R, :min_ess_bulk_all,
    :ess_per_s_R, :ess_per_s_all]
summary = combine(groupby(by_seed, [:process, :tool]), nrow => :seeds,
    :divergences => sum => :divergences, :total_draws => sum => :draws,
    :max_rhat => maximum => :max_rhat,
    [c => f => Symbol(c, "_", n) for c in columns
        for (f, n) in (median => "median", minimum => "min",
            maximum => "max")]...)
CSV.write(joinpath(@__DIR__, "results-wren", "rt-swap-summary.csv"), summary)
show(by_seed; allcols = true, allrows = true)
println()
show(summary; allcols = true)
println()
