# Simulate cases for many locations from the multi-location model itself,
# with fixed, known parameters.
#
#   julia --project=. multi-simulate.jl          # 10 locations
#   julia --project=. multi-simulate.jl 100      # any number
#
# Writes `results-multi/truth-S.csv` (the parameters), `truth-Rt-S.csv`
# (Rt by location and day) and `cases-S.csv` (cases by location and day).
# `multi-fit.jl` and `multi-bench.jl` call `simulate_locations` directly,
# so the data for any number of locations come from one fixed seed.
include(joinpath(@__DIR__, "multi.jl"))
using Random: Xoshiro

# The location parameter of a prior, the value the truth uses for the
# shared delays.
centre(d) = d.μ

# Known parameters for `S` locations, drawn once from the model's priors
# with a fixed seed: initial log Rt, Gaussian process coefficients, the
# fraction observed and the population of each location. The delays sit at
# their prior centres, and the Gaussian process magnitude and length scale,
# overdispersion, day-of-week weights and mixing share are set.
function true_values(S, data; rng = Xoshiro(20201220), m = 0.2,
        α = 0.01, ρ = 21.0)
    p = data.priors
    delay(d) = VarNamedTuple(; a = centre(d.a), b = centre(d.b))
    log_R1 = [rand(rng, p.rt.log_R1) for _ in 1:S]
    η = randn(rng, S, data.gp.m)
    # The model's parameter is the mean of log Rt over the observed days.
    walk = from_zero(CTS.simulate(summed_gp(data.gp, S),
        (; ℓ = ρ, σ = α, β = η), nothing))
    log_R_mean = log_R1 .+ vec(sum(walk; dims = 2)) ./ size(walk, 2)
    return VarNamedTuple(;
        rt = VarNamedTuple(; α, ρ, η, level = VarNamedTuple(; log_R_mean)),
        mix = VarNamedTuple(; m),
        fraction_observed = rand(rng, p.fraction_observed),
        relative_population = [rand(rng, p.population) for _ in 1:S],
        seed = VarNamedTuple(; log_I0 = log.(5.0 .+ 45.0 .* rand(rng, S))),
        gt = VarNamedTuple(; gt = delay(p.generation_time)),
        dow = VarNamedTuple(;
            share = [1.1, 1.15, 1.1, 1.05, 1.0, 0.8, 0.7] ./ 6.9),
        delay = VarNamedTuple(; inc = delay(p.reporting.incubation),
            rep = delay(p.reporting.reporting)),
        trunc = VarNamedTuple(; trunc = delay(p.truncation)),
        obs = VarNamedTuple(; dispersion = 0.1),
    )
end

# Prior mean populations between 100 thousand and 3 million, log uniform.
populations(S; rng = Xoshiro(1)) = round.(10 .^ (5 .+ 1.5 .* rand(rng, S)))

# Simulate `S` locations. Returns the fitting data (with the cases and the
# initial infections centred as EpiNow2 centres them), the true values and
# the simulated tracked quantities. `kwargs` pass to `multi_data`.
#
# EpiNow2's prior on the initial Rt, log-normal with mean 2 and sd 0.1, is
# set for the Italian data. Here the initial log Rt has a prior centred on
# log 1.05, from which the truth is drawn, so that some locations deplete
# and some barely grow.
function simulate_locations(S; seed = 1, m = 0.2,
        log_R1_prior = Normal(log(1.05), 0.1), seed_coupling = identity,
        kwargs...)
    kwargs = (; log_R1_prior, kwargs...)
    population = populations(S; rng = Xoshiro(seed))
    data = multi_data(population; kwargs...)
    truth = true_values(S, data; rng = Xoshiro(seed + 1), m)
    sim = simulate(epinow2_multi(data; seed_coupling),
        FromValues(truth, FromPrior(Xoshiro(seed + 2))))
    cases = Float64.(parameters(sim)[@vn(obs.cases)])
    fit_data = multi_data(population; cases, kwargs...)
    return (; data = fit_data, truth, tracked = tracked_quantities(sim))
end

function write_simulation(S; out = joinpath(@__DIR__, "results-multi"))
    (; data, truth, tracked) = simulate_locations(S)
    mkpath(out)
    loc = 1:S
    scalars = DataFrame(; variable = ["m", "α", "ρ", "dispersion"],
        location = 0, value = [truth[@vn(mix.m)], truth[@vn(rt.α)],
            truth[@vn(rt.ρ)], truth[@vn(obs.dispersion)]])
    per_location = DataFrame(; location = loc,
        population = vec(tracked[:population]),
        fraction_observed = truth[@vn(fraction_observed)],
        log_I0 = truth[@vn(seed.log_I0)],
        log_R_mean = truth[@vn(rt.level.log_R_mean)])
    long(x, name) = DataFrame(; location = repeat(loc, outer = length(data.dates)),
        date = repeat(data.dates, inner = S), variable = name, value = vec(x))
    CSV.write(joinpath(out, "truth-$S.csv"), scalars)
    CSV.write(joinpath(out, "truth-locations-$S.csv"), per_location)
    CSV.write(joinpath(out, "truth-series-$S.csv"), vcat(
        long(tracked[:Rt], "Rt"),
        long(tracked[:expected_observed], "expected_observed"),
        long(tracked[:latent_infections][:, (data.seeding_time + 1):end],
            "infections")))
    CSV.write(joinpath(out, "cases-$S.csv"), long(data.cases, "cases"))
    return (; data, truth, tracked)
end

if abspath(PROGRAM_FILE) == @__FILE__
    using DataFrames
end
if abspath(PROGRAM_FILE) == @__FILE__
    S = isempty(ARGS) ? 10 : parse(Int, ARGS[1])
    (; data, tracked) = write_simulation(S)
    attack = vec(sum(tracked[:latent_infections]; dims = 2)) ./
        vec(tracked[:population])
    println("locations: ", S, "  total cases: ", sum(data.cases))
    println("attack rate by location: ", round.(attack; digits = 3))
    println("peak cases by location: ", vec(maximum(data.cases; dims = 2)))
end
