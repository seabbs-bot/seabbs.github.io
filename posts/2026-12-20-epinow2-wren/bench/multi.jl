# EpiNow2 over many locations, with infections mixing between them.
#
# This is the model of `model.jl`, where every series is already
# strata × time, with two swaps: a submodel for the mixing matrix, and a prior
# that gives each location its own ascertainment.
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
    # Floored, as `growth` fails if a proposal leaves the locations unlinked.
    share = max(m, eps())
    return (1 - share) .* identity .+ share .* contacts
end

# The seed of `epinow2` grows at the rate of the coupled renewal. With
# `independent` each location's seed grows at the rate of its own initial
# Rt, as in the single-location model.
# Speed: `growth` with a dense coupling solves an (S + 1) × (S + 1) system
# for its derivative, which costs S³ and takes over from the rest of the
# model past a few hundred locations on the CPU.
independent(K) = I

# == The model ==

# `epinow2` with the locations mixing. The data give each location its own
# fraction observed, through its prior.
epinow2_multi(d::NamedTuple; kwargs...) = epinow2(d;
    mixing_model = mixing(d.priors.mixing, d.contacts, d.identity), kwargs...)

# == Inputs ==

# Proportionate mixing: each location meets the others in proportion to
# their populations.
proportionate_contacts(population) =
    repeat(permutedims(population ./ sum(population)), length(population))

# The priors, delays and calendar of the EpiNow2 baseline for `S` locations
# with prior mean populations `population` and cases `cases` (`nothing` to
# simulate).
# The initial infections are centred on the log mean of each location's
# first week of cases, as in EpiNow2, with at least one case a day.
# `log_R1_prior` replaces the baseline's prior on the initial log Rt when
# given.
function multi_data(population; cases = nothing, log_I0_mean = nothing,
        mixing_prior = Beta(2.0, 5.0), log_R1_prior = nothing,
        contacts = proportionate_contacts(population), kwargs...)
    base = epinow2_data(; kwargs...)
    S = length(population)
    if log_I0_mean === nothing
        log_I0_mean = cases === nothing ? fill(only(base.log_I0_mean), S) :
            log.(max.(vec(sum(cases[:, 1:7]; dims = 2)) ./ 7, 1.0))
    end
    return (; base..., cases, population_mean = Float64.(population),
        log_I0_mean, contacts, identity = Matrix{Float64}(I, S, S),
        priors = (; base.priors..., mixing = mixing_prior,
            fraction_observed = iid(base.priors.fraction_observed, S),
            rt = log_R1_prior === nothing ? base.priors.rt :
                (; base.priors.rt..., log_R1 = log_R1_prior)))
end
