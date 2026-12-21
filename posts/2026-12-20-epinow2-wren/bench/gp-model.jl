# The EpiNow2 model with its default Gaussian process on Rt in place of the
# weekly random walk.
#
# TEMPORARY: `epinow2_rt` below is model.jl's `epinow2` with the Rt submodel
# as its first argument. Drop it for model.jl's own once that takes one.
# == The model ==

# Series are strata × days. `priors` and `lags` hold numbers only, and the
# arrays are separate arguments, so Wren can pass each to Enzyme as it is.
# Speed: each submodel's return value is used, never its parameters.
@wren function epinow2_rt(rt_model, population, log_I0_mean, knot_to_day, dow_to_day,
        priors, lags, seeding_time)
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
    @track expected_reports = reports
    @track expected_observed = expected
    return nothing
end

# The model for the data `d`, conditioned on its case counts.
function epinow2_rt(rt_model, d::NamedTuple)
    model = epinow2_rt(rt_model, d.population, d.log_I0_mean, d.knot_to_day,
        d.dow_to_day, d.priors, d.lags, d.seeding_time)
    return model | (obs = (cases = d.cases,),)
end

# The swap: the same model with a different Rt submodel.
function epinow2_gp_model(data)
    gp = epinow2_gp(data.priors.rt)
    return epinow2_rt(centred_gp_log_R(gp.prior, gp.basis, 1), data)
end
