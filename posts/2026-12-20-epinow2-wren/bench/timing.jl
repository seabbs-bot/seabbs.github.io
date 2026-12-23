# Time a fit without its preparation. Every call to `nuts` prepares the
# model's gradient again, which under Reactant compiles it again, so a short
# first run does not take compilation out of a later one.

# Run `nuts` and return the chain, the seconds before the first chain starts
# (`prepare_s`), the seconds from then to the finished chain (`wall_s`) and
# the recorder, which keeps when each phase of each chain starts and ends.
function timed_nuts(args...; kwargs...)
    recorder = Wren.MCMCProgress.RecordingBackend()
    start = time_ns()
    chain = nuts(args...; progress = recorder, kwargs...)
    finish = time_ns()
    sampling = minimum(p.opened for (_, p) in closed_phases(recorder))
    return (; chain, prepare_s = (sampling - start) / 1e9,
        wall_s = (finish - sampling) / 1e9, recorder)
end
closed_phases(recorder) = [(c, p) for (event, c, p) in
    filter(x -> x[1] === :phase_closed, recorder.calls)]

# Print what one gradient and one draw took in a short run, so that a fit
# that would take hours can be stopped before it starts. A tree of depth d
# takes up to 2^d - 1 gradients, so the time of a gradient is a lower bound.
function report_speed((; chain, prepare_s, recorder))
    sampling = only(p for (_, p) in closed_phases(recorder)
        if p.name == "Sampling")
    seconds = (sampling.closed - sampling.opened) / 1e9
    depth = parent(chain[FlexiChains.Extra(:tree_depth)])
    println("short run: prepared in ", round(prepare_s; digits = 1),
        " s, then ", round(1e3 * seconds / length(depth); sigdigits = 3),
        " ms a draw and at least ",
        round(1e3 * seconds / sum(2.0 .^ depth .- 1); sigdigits = 3),
        " ms a gradient, for one chain")
    flush(stdout)
end
