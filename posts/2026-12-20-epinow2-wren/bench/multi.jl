# EpiNow2 over many locations, with infections mixing between them.
#
# The single-location submodels of `model.jl` are reused as they are: every
# series there is already strata × time. What is new is one submodel for the
# mixing matrix, and a top-level model that passes the matrix to the seeding
# and the renewal and gives each location its own ascertainment.
#
# Shared by all locations: the delays, the overdispersion, the Gaussian
# process magnitude and length scale, the day-of-week effect and the mixing
# share `m`. One per location: the mean log Rt and its Gaussian process
# coefficients, the initial infections, the population and the fraction
# observed.
#
# The speed choices of `model.jl` carry over. The mixing matrix is dense, so
# each day of the renewal costs S² for S locations; a contact pattern with
# structure (a few groups, or rank one as here) could be a coupling type
# that costs S, at the price of more code.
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

# How the seed sees the mixing. `coupled` grows every location's seed at
# the rate of the coupled renewal. `independent` grows each at the rate of
# its own initial Rt, as the single-location model does.
# Speed: `growth` with a dense coupling solves an (S + 1) × (S + 1) system
# for its derivative, which costs S³ and takes over from the rest of the
# model past a few hundred locations on the CPU.
coupled(K) = K
independent(K) = I

# == The model ==

# The single-location model with the lines marked "new" or "changed".
@wren function epinow2_multi(population, log_I0_mean, contacts, identity,
        gp_ϕ, hsgp, dow_to_day, priors, lags, seeding_time, seed_coupling)
    strata, days = length(population), size(dow_to_day, 2)

    R = exp.(rt ~ gp_log_R(priors.rt, gp_ϕ, hsgp, strata))
    g = (gt ~ generation_interval(priors.generation_time, lags.generation))
    K = (mix ~ mixing(priors.mixing, contacts, identity))  # new

    @iid fraction_observed ~ priors.fraction_observed size = strata  # changed
    # Changed: the seed grows at the rate of the coupled renewal, and the
    # renewal mixes the locations, both through `K`.
    seed = (seed ~ seed_infections(log_I0_mean, priors.log_I0_sd, g, R[:, 1],
        fraction_observed, seeding_time, seed_coupling(K)))
    infections = renewal(g, seed, population, priors.pop_floor, K)(R;
        history = seed)

    dow = (dow ~ day_of_week(dow_to_day))
    kernel = (delay ~ reporting_delay(priors.reporting, lags))
    reports = Convolution(kernel)(infections; history = seed,
        gain = fraction_observed .* dow)

    # Changed: every location shares the truncation, so its share of
    # reports is one row, which broadcasts over the locations.
    # Speed: under Reactant the transposed convolution runs a scalar loop
    # per stratum, which stops tracing near 1000 locations.
    share = (trunc ~ truncation(priors.truncation, lags.truncation, 1, days))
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
        d.identity, d.gp_basis.ϕ, d.gp_basis.hsgp, d.dow_to_day, d.priors,
        d.lags, d.seeding_time, d.seed_coupling)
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
# first week of cases, as in EpiNow2, with at least one case a day. The
# seed is `coupled` to the mixing unless `seed_coupling = independent`.
# `log_R1_prior` replaces the baseline's prior on the initial log Rt when
# given.
function multi_data(population; cases = nothing, log_I0_mean = nothing,
        mixing_prior = Beta(2.0, 5.0), log_R1_prior = nothing,
        seed_coupling = coupled,
        contacts = proportionate_contacts(population), kwargs...)
    base = epinow2_data(; kwargs...)
    S = length(population)
    if log_I0_mean === nothing
        log_I0_mean = cases === nothing ? fill(only(base.log_I0_mean), S) :
            log.(max.(vec(sum(cases[:, 1:7]; dims = 2)) ./ 7, 1.0))
    end
    return (; base..., cases, population = Float64.(population),
        log_I0_mean, contacts, identity = Matrix{Float64}(I, S, S),
        seed_coupling,
        priors = (; base.priors..., mixing = mixing_prior,
            rt = log_R1_prior === nothing ? base.priors.rt :
                (; base.priors.rt..., log_R1 = log_R1_prior)))
end
