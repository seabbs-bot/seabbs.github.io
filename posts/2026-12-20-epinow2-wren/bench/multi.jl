# EpiNow2 over many locations, with infections mixing between them.
#
# The single-location submodels of `model.jl` are reused as they are: every
# series there is already strata × time. What is new is one submodel for the
# mixing matrix, and a top-level model that passes the matrix to the seeding
# and the renewal and gives each location its own ascertainment.
#
# Shared by all locations: the delays, the overdispersion, the random walk's
# step size, the day-of-week effect and the mixing share `m`.
# One per location: the initial log Rt and its weekly steps, the initial
# infections, the population and the fraction observed.
#
# Speed choices, each marked "Speed:" below, add to those of `model.jl`.
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "inputs.jl"))

# == Mixing ==

# A share `m` of each location's infection pressure comes from a fixed
# pattern of contacts `P` (rows sum to one), and the rest from itself:
#   K = (1 - m) I + m P.
# Speed: one broadcast over a fixed identity, which Reactant traces as a
# single fused operation.
@wren function mixing(prior, contacts, identity)
    m ~ prior
    return (1 - m) .* identity .+ m .* contacts
end

# == Reproduction number ==

# The weekly random walk of `model.jl`, with its steps written as standard
# normal noise times the step size, as EpiNow2 writes them.
# Speed: with many locations sharing one step size, steps drawn with that
# size make a funnel that NUTS explores slowly and with bias.
@wren function noncentred_random_walk_log_R(prior, knot_to_day, strata)
    @iid log_R1 ~ prior.log_R1 size = strata
    step_sd ~ prior.step_sd
    @iid noise ~ Normal(0.0, 1.0) size = (strata, size(knot_to_day, 1))
    return RANDOM_WALK(; history = reshape(log_R1, :, 1),
        add = (step_sd .* noise) * knot_to_day)
end

# == The model ==

# The single-location model with the lines marked "new" or "changed".
@wren function epinow2_multi(population, log_I0_mean, contacts, identity,
        knot_to_day, dow_to_day, priors, lags, seeding_time)
    strata, days = length(population), size(knot_to_day, 2)

    R = exp.(rt ~ noncentred_random_walk_log_R(priors.rt, knot_to_day,
        strata))  # changed: non-centred
    g = (gt ~ generation_interval(priors.generation_time, lags.generation))
    K = (mix ~ mixing(priors.mixing, contacts, identity))  # new

    @iid fraction_observed ~ priors.fraction_observed size = strata  # changed
    # The seed grows at the rate of the coupled renewal (changed: K).
    seed = (seed ~ seed_infections(log_I0_mean, priors.log_I0_sd, g, R[:, 1],
        fraction_observed, seeding_time, K))
    infections = renewal(g, seed, population, priors.pop_floor, K)(R;
        history = seed)  # changed: K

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
    @track expected_reports = reports
    @track expected_observed = expected
    return nothing
end

# The model for the data `d`, conditioned on its case counts when it has
# them.
function epinow2_multi(d::NamedTuple)
    model = epinow2_multi(d.population, d.log_I0_mean, d.contacts,
        d.identity, d.knot_to_day, d.dow_to_day, d.priors, d.lags,
        d.seeding_time)
    return d.cases === nothing ? model : model | (obs = (cases = d.cases,),)
end

# == Inputs ==

# Proportionate mixing: each location meets the others in proportion to
# their populations.
proportionate_contacts(population) =
    repeat(permutedims(population ./ sum(population)), length(population))

# The priors, delays and calendar of the EpiNow2 baseline for `S` locations
# with populations `population` and cases `cases` (`nothing` to simulate).
# The initial infections are centred on the log mean of each location's
# first week of cases, as in EpiNow2. `log_R1_prior` replaces the baseline's
# prior on the initial log Rt when given.
function multi_data(population; cases = nothing, log_I0_mean = nothing,
        mixing_prior = Beta(2.0, 5.0), log_R1_prior = nothing,
        contacts = proportionate_contacts(population), kwargs...)
    base = epinow2_data(; kwargs...)
    S = length(population)
    if log_I0_mean === nothing
        log_I0_mean = cases === nothing ? fill(only(base.log_I0_mean), S) :
            log.(vec(sum(cases[:, 1:7]; dims = 2)) ./ 7)
    end
    return (; base..., cases, population = Float64.(population),
        log_I0_mean, contacts, identity = Matrix{Float64}(I, S, S),
        priors = (; base.priors..., mixing = mixing_prior,
            rt = log_R1_prior === nothing ? base.priors.rt :
                (; base.priors.rt..., log_R1 = log_R1_prior)))
end
