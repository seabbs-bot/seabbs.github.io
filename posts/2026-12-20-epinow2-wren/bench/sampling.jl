# The sampler settings and posterior summaries that `fit.jl` and
# `multi-fit.jl` share.
using DynamicHMC, FlexiChains, MCMCDiagnosticTools
using Statistics: mean, std, quantile

# EpiNow2's defaults: 500 warmup and 500 kept draws per chain, a target
# acceptance of 0.9 and a maximum tree depth of 12. Stan's 500 warmup
# iterations are windows of 75, 25, 50, 100, 200 and 50, as here.
warmup(; init_steps = 75, middle_steps = 25, doubling_stages = 4,
    terminating_steps = 50) = DynamicHMC.default_warmup_stages(;
    init_steps, middle_steps, doubling_stages, terminating_steps,
    stepsize_adaptation = DynamicHMC.DualAveraging(; δ = 0.9))
# For the runs that only compile or test the scripts.
short_warmup() = warmup(; init_steps = 20, middle_steps = 20,
    doubling_stages = 1, terminating_steps = 20)
algorithm = DynamicHMC.NUTS(; max_depth = 12)

# Draws of `vn` as iterations × chains × elements.
function draw_array(chain, vn)
    x = parent(chain[vn])
    first(x) isa Number && return reshape(Float64.(x), size(x)..., 1)
    return permutedims(stack(vec.(x)), (2, 3, 1))
end

function quantiles(x)
    q = quantile(vec(x), [0.05, 0.25, 0.5, 0.75, 0.95])
    return (; q5 = q[1], q25 = q[2], q50 = q[3], q75 = q[4], q95 = q[5])
end

function summarise(name, x)
    ess_bulk, rhat = MCMCDiagnosticTools.ess_rhat(x)
    ess_tail = MCMCDiagnosticTools.ess(x; kind = :tail)
    return (; variable = name, mean = mean(x), sd = std(x), quantiles(x)...,
        rhat, ess_bulk, ess_tail)
end

# Sampler diagnostics by chain.
function sampler_diagnostics(chain)
    stat(name, j) = parent(chain[FlexiChains.Extra(name)])[:, j]
    return DataFrame([(;
        chain = j,
        divergences = sum(stat(:is_divergent, j)),
        max_treedepth_hits = sum(stat(:is_max_depth, j)),
        max_treedepth = 12, target_acceptance = 0.9,
        step_size = first(stat(:step_size, j)),
        mean_tree_depth = mean(stat(:tree_depth, j)),
        mean_acceptance = mean(stat(:acceptance_rate, j)),
    ) for j in 1:4])
end
