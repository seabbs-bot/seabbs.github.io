using ComposableRecurrences

# A renewal of infections, then a delay from infection to report.
gi = [0.05, 0.2, 0.3, 0.25, 0.12, 0.08]
renewal = Recurrence(gi)
delay = Convolution([0.0, 0.1, 0.25, 0.3, 0.2, 0.1, 0.05])

# Expected reports for S strata over T days, from log R (an S × T matrix).
function expected_reports(logR, m)
    infections = m.renewal(exp.(logR); history = m.seed)
    return m.delay(infections; gain = m.gain, history = m.seed)
end

# Poisson log likelihood of observed reports, up to a constant.
function loglik(logR, m, data)
    mu = expected_reports(logR, m)
    return sum(data .* log.(mu) .- mu)
end

# S outbreaks, each with its own R wave, seeded with 10 infections a day.
function simulate(S, T)
    logR = [0.3 * sin(2pi * t / 60 + s) for s in 1:S, t in 1:T]
    m = (; renewal, delay, seed = fill(10.0, S, length(gi)), gain = 0.4)
    data = round.(expected_reports(logR, m))
    return logR, m, data
end
