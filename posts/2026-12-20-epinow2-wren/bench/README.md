# Reproduce the Wren results

Run these commands from this folder with Julia 1.13.5.
`epinow2/` fits the EpiNow2 baseline and writes `data/`, which the Julia scripts read (see `epinow2/README.md`).
`model.jl` is the model shown in the post, and `inputs.jl` reads the data and priors from `data/spec.json`.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. check.jl
julia --project=. prior-predictive.jl
julia -t 1 --project=. bench.jl
julia -t 4 --project=. fit-cpu.jl enzyme
julia -t 4 --project=. fit-cpu.jl reactant
```

`check.jl` compares the model with five EpiNow2 posterior draws (`data/check_draws.csv`), Enzyme with ForwardDiff, and Reactant with Enzyme.
`prior-predictive.jl` simulates 200 draws from the model without its data, and writes quantiles by day and 20 trajectories.
`bench.jl` times the log density and its gradient at the EpiNow2 posterior mean on one thread.
`fit-cpu.jl` runs NUTS with EpiNow2's settings: four chains on four threads, 500 warmup and 500 kept draws each, a target acceptance of 0.9 and a maximum tree depth of 12.
It writes summaries in the shapes of `epinow2/results/` to `results-wren/`, with the backend in each filename.
Its `predicted_cases` are posterior predictive draws from the same model, deconditioned and simulated at each posterior draw.
The wall time excludes compilation, which a short run does first.

Reactant cannot trace CensoredDistributions, so the Reactant runs take the closed-form censored delays in `closed-form-delays.jl`.
They match CensoredDistributions to 1e-14.
Reactant writes its compilation cache to `~/.julia/scratchspaces`.
