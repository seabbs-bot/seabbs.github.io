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
# - the renewal, the delays, the random walk and the truncation are
#   ComposableRecurrences operators, which carry their own gradients;
# - fixed inputs (indicators, the random walk operator) are built once,
#   outside the model;
# - nothing indexes single elements in the hot path, so Reactant can trace
#   the model.
using Wren, Wren.Dists
using LinearAlgebra: I
using Random: AbstractRNG
using Statistics: mean
using SpecialFunctions: loggamma
using ComposableRecurrences
using ComposableRecurrences: Depletion, delay_masses, growth,
    exponential_history, Interfaces, @implements, Arguments, PieceInterface,
    Step

# == Delays ==

include(joinpath(@__DIR__, "closed-form-delays.jl"))

# Masses on lags 0 to n - 1, renormalised over those lags as EpiNow2 does.
normalise(p) = p ./ sum(p)

# Delay families by the parameters EpiNow2 samples, double interval censored
# in closed form (`closed-form-delays.jl`), so the same model runs on the CPU
# and under Reactant. They match CensoredDistributions to rounding
# (`check.jl`).
gamma_by_rate(shape, rate) = censored_gamma_by_rate(shape, rate)
lognormal(μ, σ) = censored_lognormal(μ, σ)

# A delay with uncertain parameters, returned as its masses. `prior.family`
# builds the delay from its two parameters.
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

# A random walk carries a value forward and adds each step to it.
# Speed: built once rather than on every evaluation.
const random_walk = Recurrence([1.0])

# A weekly random walk on log Rt. Each step lands on the first day of a
# week through `knot_to_day`, a fixed steps × days indicator built once.
# Speed: one `@iid` statement per array, and a matrix product in place of
# indexing days into weeks.
@wren function random_walk_log_R(prior, knot_to_day, strata)
    @iid log_R1 ~ prior.log_R1 size = strata
    step_sd ~ prior.step_sd
    @iid steps ~ Normal(0.0, step_sd) size = (strata, size(knot_to_day, 1))
    return random_walk(; history = reshape(log_R1, :, 1),
        add = steps * knot_to_day)
end

# The same walk as EpiNow2 parametrises it, which NUTS samples about twice
# as fast. The data pin down the mean of log Rt over the observed days far
# better than log R1 or any single step, so here that mean is the parameter.
# Drawing it given the steps keeps the prior of R1: log R1 is the mean less
# the walk's own mean, `shift`, as the walk starts at zero.
@wren function centred_random_walk_log_R(prior, knot_to_day, strata)
    step_sd ~ prior.step_sd
    @iid steps ~ Normal(0.0, step_sd) size = (strata, size(knot_to_day, 1))
    walk = random_walk(; history = zeros(strata, 1), add = steps * knot_to_day)
    shift = vec(mean(walk; dims = 2))
    log_R_mean ~ MvNormalScale(prior.log_R1.μ .+ shift, prior.log_R1.σ * I)
    return log_R_mean .+ walk .- shift
end

# == Infections ==

# Infections before the first observed day, growing at the rate that the
# initial Rt and the generation interval `g` imply. `coupling` mixes strata,
# and the default `I` leaves them independent. `growth` solves for the
# rate and differentiates it with one Newton step from the root.
@wren function seed_infections(mean, sd, g, R1, fraction_observed, days,
        coupling = I)
    log_I0 ~ MvNormalScale(mean, sd * I)
    rate = growth(Recurrence(g; coupling), PerStratum(R1)).rate
    I0 = exp.(log_I0 .- rate) ./ fraction_observed
    return exponential_history(I0, rate, days)
end

# EpiNow2's depletion form: the hazard R λ / S on the susceptible pool S,
# with S floored at `floor` as EpiNow2 does, so the pool is never empty.
# It is ComposableRecurrences' `Hazard(false)` with that floor added.
# A new form is a `step` method, and its `step_pullback` is the step's
# derivative in closed form, as the built-in forms have.
struct FlooredHazard{F}
    floor::F
end
function ComposableRecurrences.step(::FlooredHazard, θ, v, s)
    S = max(s, θ.floor)
    y = -S * expm1(-v / S)
    return y, s - y
end
# With x = v / S: ∂y/∂v = exp(-x), ∂y/∂S = 1 - exp(-x) - x exp(-x), and
# the pool left is s - y.
function ComposableRecurrences.step_pullback(::FlooredHazard, θ, v, s, ȳ,
        s̄′)
    floored = s <= θ.floor
    S = ifelse(floored, θ.floor, s)
    x = v / S
    em = expm1(-x)
    e = em + 1
    w = ȳ - s̄′
    S̄ = w * (-em - x * e)
    return w * e, s̄′ + ifelse(floored, zero(S̄), S̄),
        (; floor = ifelse(floored, S̄, zero(S̄)))
end
# Registered as a piece whose pullback CR checks against dual numbers, above
# and below the floor.
@implements PieceInterface{(:pullback,)} FlooredHazard [
    Arguments(; piece = FlooredHazard(1.0), role = Step(),
        args = ([2.0, 0.5], [80.0, 0.3], 100.0)),
]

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
@wren function day_of_week(dow_to_day)
    n = size(dow_to_day, 1)
    @iid weight ~ Exponential(1.0) size = n
    return n .* ((weight ./ sum(weight))' * dow_to_day)
end

# The share of each day's reports made by the last day, from the right
# truncation delay. It is the transpose of the delay's convolution applied
# to ones.
@wren function truncation(prior, n, strata, days)
    pmf = (trunc ~ delay_pmf(prior, n))
    return Convolution(pmf)'(ones(strata, days))
end

# Negative binomial counts with means `μ` and overdispersion `φ`, Stan's
# `neg_binomial_2`, over a whole array at once. A distribution is a type
# with a log density and a sampler.
struct NegativeBinomial2{M, P}
    μ::M
    φ::P
end
function Wren.logdensityof(d::NegativeBinomial2, y)
    (; μ, φ) = d
    return sum(@. loggamma(y + φ) - loggamma(φ) - loggamma(y + 1) +
        φ * (log(φ) - log(φ + μ)) + y * (log(μ) - log(φ + μ)))
end
function Base.rand(rng::AbstractRNG, d::NegativeBinomial2)
    λ = rand.(Ref(rng), Gamma.(d.φ, d.μ ./ d.φ))
    return rand.(Ref(rng), Poisson.(λ))
end

# Negative binomial reports with mean `expected` and overdispersion φ.
# Speed: one statement for all days, with a log density over the array.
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
# `rt_model` is the submodel for log Rt, strata × days, built with its own
# inputs, so another Rt process is one argument.
# Speed: each submodel's return value is used, never its parameters.
@wren function epinow2(population, log_I0_mean, knot_to_day, dow_to_day,
        priors, lags, seeding_time; rt_model = centred_random_walk_log_R(
            priors.rt, knot_to_day, length(population)))
    strata, days = length(population), size(knot_to_day, 2)

    R = exp.(rt ~ rt_model)
    g = (gt ~ generation_interval(priors.generation_time, lags.generation))

    fraction_observed ~ priors.fraction_observed
    seed = (seed ~ seed_infections(log_I0_mean, priors.log_I0_sd, g, R[:, 1],
        fraction_observed, seeding_time))
    infections = renewal(g, seed, population, priors.pop_floor)(R;
        history = seed)

    dow = (dow ~ day_of_week(dow_to_day))
    kernel = (delay ~ reporting_delay(priors.reporting, lags))
    reports = Convolution(kernel)(infections; history = seed,
        gain = fraction_observed .* dow)

    share = (trunc ~ truncation(priors.truncation, lags.truncation,
        strata, days))
    expected = reports .* share
    obs ~ negative_binomial(expected, priors.dispersion)

    @track Rt = R
    @track latent_infections = hcat(seed, infections)
    # The daily growth rate of infections, as EpiNow2 reports it.
    @track growth_rate = diff(log.(infections); dims = 2)
    @track expected_reports = reports
    @track expected_observed = expected
    return nothing
end

# The model for the data `d`, conditioned on its case counts.
function epinow2(d::NamedTuple; rt_model = centred_random_walk_log_R(
        d.priors.rt, d.knot_to_day, length(d.population)))
    model = epinow2(d.population, d.log_I0_mean, d.knot_to_day,
        d.dow_to_day, d.priors, d.lags, d.seeding_time; rt_model)
    return model | (obs = (cases = d.cases,),)
end
