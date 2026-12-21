# The EpiNow2 model with its default Gaussian process on Rt in place of the
# weekly random walk: the same model with a different Rt submodel.
function epinow2_gp_model(data)
    gp = epinow2_gp(data.priors.rt)
    return epinow2(data; rt_model = centred_gp_log_R(gp.prior, gp.basis, 1))
end
