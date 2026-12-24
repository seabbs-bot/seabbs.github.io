# The EpiNow2 model as Wren submodels built on ComposableRecurrences.
#
# Every series is strata × time, with one stratum for EpiNow2 itself, so the
# multi-location model reuses these submodels as they are.
#
# Choices made for speed, each marked "Speed:" below:
# - submodels return what the parent needs, so Wren never builds their
#   parameters for the gradient;
# - priors on arrays are single `@iid` statements and the likelihood is one
#   statement over all days, with no `~` in a loop;
# - the renewal and the delays are ComposableRecurrences operators, which
#   carry their own gradients, and the Gaussian process and random walks are
#   ComposableTimeSeries blocks built on them;
# - the Gaussian process block, which holds a basis that never changes, is
#   built once, outside the model;
# - nothing indexes single elements in the hot path, so Reactant can trace
#   the model.
using Wren, Wren.Dists
using WrenCore: iid
using LinearAlgebra: I
using Random: AbstractRNG
using Statistics: mean
using SpecialFunctions: loggamma
using KernelFunctions: Matern32Kernel
using ComposableRecurrences
import ComposableTimeSeries as CTS
using ComposableRecurrences: Depletion, delay_masses, exponential_history,
    growth

include(joinpath(@__DIR__, "wren-delays.jl"))

# == Delays ==

# Masses on lags 0 to n - 1, renormalised over those lags as EpiNow2 does.
normalise(p) = p ./ sum(p)

# A delay with uncertain parameters, as its masses by day. `prior.family`
# builds one of Wren's distributions from the two parameters, and
# `wren-delays.jl` censors both of the delay's events.
@wren function delay_pmf(prior, n)
    a ~ prior.a
    b ~ prior.b
    return normalise(delay_masses(prior.family(a, b), n))
end

# The generation interval: the delay without lag 0, which is the kernel of
# a renewal process.
@wren function generation_interval(prior, n)
    pmf = (gt ~ delay_pmf(prior, n))
    return normalise(pmf[2:end])
end

# Incubation then reporting, each censored on its own and then convolved.
@wren function reporting_delay(prior, n)
    incubation = (inc ~ delay_pmf(prior.incubation, n.incubation))
    reporting = (rep ~ delay_pmf(prior.reporting, n.reporting))
    return delay_masses((incubation, reporting), n.total)
end

# == Reproduction number ==

# Each Rt model is a path for log Rt that starts from zero, one row per
# stratum, built by summing changes with ComposableTimeSeries.jl's
# `Differencing(1)` block.
from_zero(path) = hcat(zero(path[:, 1:1]), path)

# Every path then gets its level. The parameter is the mean of log Rt over the
# observed days, as in EpiNow2, as the data pin it down far better than R1 and
# NUTS samples it faster. Drawing it given the path keeps the prior of R1: log
# R1 is the mean plus the centred path's first day.
@wren function around_mean(path, log_R1)
    centred = path .- mean(path; dims = 2)
    log_R_mean ~ MvNormalScale(log_R1.μ .- centred[:, 1], log_R1.σ * I)
    return log_R_mean .+ centred
end

# EpiNow2's default: a Hilbert space approximate Gaussian process
# (Riutort-Mayol et al. 2023) with a Matérn 3/2 kernel on the daily changes
# in log Rt, summed over days. `gp` holds the number of basis functions `m`,
# the number of changes `n` and the boundary factor `c`.
# Speed: the block works out its basis when it is built, so it is built once,
# outside the model.
summed_gp(gp, strata) = CTS.replicate(
    CTS.chain(CTS.HSGP(Matern32Kernel(); gp...), CTS.Differencing(1)), strata)

# Its magnitude is α and its length scale ρ, and each stratum has its own
# weights η on the `m` basis functions.
@wren function gp_log_R(prior, summed_gp, m, strata)
    α ~ prior.α
    ρ ~ prior.ρ
    @iid η ~ Normal(0.0, 1.0) size = (strata, m)
    walk = CTS.simulate(summed_gp, (; ℓ = ρ, σ = α, β = η), nothing)
    return (level ~ around_mean(from_zero(walk), prior.log_R1))
end
gp_log_R(prior, gp::NamedTuple, strata) =
    gp_log_R(prior, summed_gp(gp, strata), gp.m, strata)

# The alternatives are random walks, as `rt_opts(rw = 7)` (weekly) or
# `rt_opts(rw = 1)` (daily), with a step of sd `step_sd` every `rw` days and
# Rt constant between steps.
@wren function random_walk_log_R(prior, rw, days, strata)
    step_sd ~ prior.step_sd
    @iid steps ~ Normal(0.0, step_sd) size = (strata, days ÷ rw)
    walk = CTS.simulate(CTS.Differencing(1), (;), nothing; input = steps)
    path = from_zero(walk)[:, 1 .+ (1:days) .÷ rw]
    return (level ~ around_mean(path, prior.log_R1))
end

# == Infections ==

# Infections before the first observed day, growing at the rate that the
# initial Rt and the generation interval `g` imply. `coupling` mixes strata,
# and the default `I` leaves them independent.
@wren function seed_infections(mean, sd, g, R1, fraction_observed, days,
        coupling = I)
    log_I0 ~ MvNormalScale(mean, sd * I)
    rate = growth(Recurrence(g; coupling), PerStratum(R1)).rate
    I0 = exp.(log_I0 .- rate) ./ fraction_observed
    return exponential_history(I0, rate, days)
end

# Strata that do not mix: a submodel with no parameters.
@wren function no_mixing()
    return I
end

# EpiNow2's depletion form: the hazard R λ / S on the susceptible pool S,
# with S floored at `floor` as EpiNow2 does, so the pool is never empty.
# A new form is a `step` method, which ComposableRecurrences differentiates.
struct FlooredHazard{F}
    floor::F
end
function ComposableRecurrences.step(::FlooredHazard, θ, v, s)
    S = max(s, θ.floor)
    y = -S * expm1(-v / S)
    return y, s - y
end

# The renewal equation, drawing infections from each stratum's population.
# The pool starts at the floor if the seeds alone exhaust the population, as
# a sampler's first steps can propose.
function renewal(g, seed, population, floor, coupling = I)
    S0 = max.(population .- vec(sum(seed; dims = 2)), floor)
    pool = Depletion(PerStratum(population), FlooredHazard(floor);
        pools = (S = PerStratum(S0),))
    return Recurrence(g; coupling, modifiers = (pool,))
end

# == Observations ==

# The day-of-week effect as a multiplier on each day, mean one over a week.
# Normalised independent Exponential(1) weights are a Dirichlet(1) simplex,
# which Reactant can trace where Wren's simplex transform cannot yet.
# `weekday` is each day's place in the week, 1 to 7.
@wren function day_of_week(weekday)
    @iid weight ~ Exponential(1.0) size = 7
    return (7 .* weight ./ sum(weight))[weekday]'
end

# The share of each day's reports made by the last day, from the right
# truncation delay: its CDF at the days left, in one row for all strata.
@wren function truncation(prior, n, days)
    pmf = (trunc ~ delay_pmf(prior, n))
    return cumsum(pmf)[min.(days:-1:1, n)]'
end

# Negative binomial counts with means `μ` and overdispersion `φ`, Stan's
# `neg_binomial_2`, over a whole array at once. WrenDists' own gives NaN
# under Reactant for counts this large.
# Speed: the terms in φ alone are worked out once, not once a day.
struct NegativeBinomial2{M, P}
    μ::M
    φ::P
end
function Wren.logdensityof(d::NegativeBinomial2, y)
    (; μ, φ) = d
    return length(y) * (φ * log(φ) - loggamma(φ)) +
        sum(@. loggamma(y + φ) - loggamma(y + 1) + y * log(μ) -
            (y + φ) * log(μ + φ))
end
function Base.rand(rng::AbstractRNG, d::NegativeBinomial2)
    λ = rand.(Ref(rng), Gamma.(d.φ, d.μ ./ d.φ))
    return rand.(Ref(rng), Poisson.(λ))
end

# `cases` is a variable here, not data: the model is conditioned on the
# data below, so deconditioning it simulates cases instead.
@wren function negative_binomial(expected, prior)
    dispersion ~ prior
    cases ~ NegativeBinomial2(expected, inv(dispersion^2))
    return cases
end

# == The model ==

# Series are strata × days. `priors` and `lags` hold numbers only, and the
# arrays are separate arguments, so Wren can pass each to Enzyme as it is.
# The keyword arguments are what a variant swaps, each a submodel built with
# its own inputs: `rt_model` returns log Rt, strata × days, and
# `mixing_model` the matrix that mixes infections between strata, or `I` for
# none. The seed grows at the rate of the mixed renewal unless
# `seed_coupling` maps the matrix to another, such as `I`.
# Speed: each submodel's return value is used, never its parameters.
@wren function epinow2(population_mean, log_I0_mean, weekday, priors, lags,
        seeding_time; rt_model, mixing_model, seed_coupling)
    R = exp.(rt ~ rt_model)
    g = (gt ~ generation_interval(priors.generation_time, lags.generation))
    K = (mix ~ mixing_model)

    fraction_observed ~ priors.fraction_observed
    seed = (seed ~ seed_infections(log_I0_mean, priors.log_I0_sd, g, R[:, 1],
        fraction_observed, seeding_time, seed_coupling(K)))
    # Each stratum's population, as a multiple of its prior mean.
    @iid relative_population ~ priors.population size = length(population_mean)
    population = population_mean .* relative_population
    infections = renewal(g, seed, population, priors.pop_floor, K)(R;
        history = seed)

    dow = (dow ~ day_of_week(weekday))
    kernel = (delay ~ reporting_delay(priors.reporting, lags))
    reports = Convolution(kernel)(infections; history = seed,
        gain = fraction_observed .* dow)

    share = (trunc ~ truncation(priors.truncation, lags.truncation,
        length(weekday)))
    expected = reports .* share
    obs ~ negative_binomial(expected, priors.dispersion)

    @track Rt = R
    @track population = population
    @track latent_infections = hcat(seed, infections)
    # The daily growth rate of infections, as EpiNow2 reports it.
    @track growth_rate = diff(log.(infections); dims = 2)
    @track expected_reports = reports
    @track expected_observed = expected
    return nothing
end

# The model for the data `d`, conditioned on its case counts when it has
# them. The defaults are EpiNow2's: a Gaussian process on Rt and no mixing.
function epinow2(d::NamedTuple;
        rt_model = gp_log_R(d.priors.rt, d.gp, length(d.population_mean)),
        mixing_model = no_mixing(), seed_coupling = identity)
    model = epinow2(d.population_mean, d.log_I0_mean, d.weekday, d.priors,
        d.lags, d.seeding_time; rt_model, mixing_model, seed_coupling)
    return d.cases === nothing ? model : model | (obs = (cases = d.cases,),)
end
