# Fit time, effective sample size and sampler diagnostics for each Rt
# process (EpiNow2's default Gaussian process, then the daily and weekly
# random walks that can replace it) fitted with EpiNow2 and with Wren.
#
#   julia --project=. rt-swap-summary.jl
#
# Reads the timing and diagnostics files of each fit and writes
# `results-wren/rt-swap-summary.csv`, skipping fits that have not been run.
# Wren's sampler does not record the Hamiltonian energy, so it has no E-BFMI;
# its column is missing and the mean tree depth stands in.
using CSV, DataFrames
using Statistics: mean

const EPINOW2 = joinpath(@__DIR__, "epinow2")

fits = [
    ("Gaussian process", "EpiNow2", joinpath(EPINOW2, "results"), nothing),
    ("Gaussian process", "Wren", joinpath(@__DIR__, "results-wren"),
        "cpu-enzyme"),
    ("daily random walk", "EpiNow2", joinpath(EPINOW2, "results-rw1"),
        nothing),
    ("daily random walk", "Wren", joinpath(@__DIR__, "results-rw1"),
        "cpu-enzyme"),
    ("weekly random walk", "EpiNow2", joinpath(EPINOW2, "results-rw7"),
        nothing),
    ("weekly random walk", "Wren", joinpath(@__DIR__, "results-rw7"),
        "cpu-enzyme"),
]

file(dir, name, run) = joinpath(dir,
    run === nothing ? "$name.csv" : "$name-$run.csv")

function summary_row(process, tool, dir, run)
    t = only(eachrow(CSV.read(file(dir, "timing", run), DataFrame)))
    d = CSV.read(file(dir, "diagnostics", run), DataFrame)
    c = CSV.read(file(dir, "timing_chains", run), DataFrame)
    epinow2 = tool == "EpiNow2"
    draws = epinow2 ? t.total_draws ÷ 4 : t.draws_per_chain
    return (; process, tool,
        delays = epinow2 ? "primarycensored" : "CensoredDistributions",
        draws_per_chain = draws,
        wall_time_s = t.wall_time_s,
        warmup_max_s = maximum(c.warmup), sampling_max_s = maximum(c.sampling),
        min_ess_bulk_R = t.min_ess_bulk_R, ess_per_s_R = t.ess_per_s_R_wall,
        min_ess_bulk_all = t.min_ess_bulk_all,
        ess_per_s_all = t.ess_per_s_all_wall,
        divergences = sum(d.divergences),
        ebfmi_min = epinow2 ? minimum(d.ebfmi) : missing,
        ebfmi_max = epinow2 ? maximum(d.ebfmi) : missing,
        mean_tree_depth = mean(epinow2 ? d.mean_treedepth : d.mean_tree_depth),
        mean_leapfrog = epinow2 ? mean(d.mean_n_leapfrog) : missing,
        step_size = mean(epinow2 ? d.mean_stepsize : d.step_size))
end

rows = [summary_row(f...) for f in fits
    if isfile(file(f[3], "timing", f[4]))]
summary = DataFrame(rows)
CSV.write(joinpath(@__DIR__, "results-wren", "rt-swap-summary.csv"), summary)
show(summary; allcols = true)
println()
