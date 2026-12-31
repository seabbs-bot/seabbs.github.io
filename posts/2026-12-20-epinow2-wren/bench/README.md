# Reproduce the Wren results

Run these commands from this folder with Julia 1.13.6.
`epinow2/` fits the EpiNow2 baseline and writes `data/`, which the Julia scripts read (see `epinow2/README.md`).
`model.jl` is the model shown in the post, and `inputs.jl` reads the data and priors from `data/spec.json`.
Its Rt model is EpiNow2's default, a Hilbert space approximate Gaussian process, from ComposableTimeSeries.jl's `HSGP` block followed by `Differencing(1)`.
Daily and weekly random walks, built from the same `Differencing(1)` block, replace it through the `rt_model` keyword of `epinow2(data)`.
ReparameterisedDistributions.jl turns the log normal priors that EpiNow2 takes by their mean and sd into meanlog and sdlog.
The fits run on the model optimised by WrenOpt's `optimize_model`.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. check.jl
julia --project=. prior-predictive.jl
julia -t 1 --project=. bench.jl
julia -t 4 --project=. fit.jl enzyme
julia -t 4 --project=. fit.jl reactant
WREN_RT=rw1 julia -t 4 --project=. fit.jl enzyme
WREN_RT=rw7 julia -t 4 --project=. fit.jl enzyme
julia --project=. rt-swap-summary.jl
```

On a Linux machine with a CUDA GPU, the same scripts run Reactant on the GPU:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia -t 1 --project=. bench.jl reactant gpu
julia -t 1 --project=. fit.jl reactant gpu
julia -t 1 --project=. host-calls.jl gpu
```

`check.jl` compares the model with five EpiNow2 posterior draws (`data/check_draws.csv`), Enzyme with ForwardDiff and Mooncake, Reactant with Enzyme, the Gaussian process weights with ApproximateGPs' `spectral_weights`, and the model optimised by WrenOpt with the model as written.
It does the same for the daily and weekly random walks, against the EpiNow2 fits in `epinow2/results-rw1/` and `epinow2/results-rw7/`.
`prior-predictive.jl` simulates 200 draws from the model without its data, and writes quantiles by day and 20 trajectories.
`bench.jl` times the log density and its gradient at the EpiNow2 posterior mean on one thread, for the model as written and optimised by WrenOpt.
Its arguments pick a backend (`enzyme`, `forwarddiff` or `reactant`, default all) and a device (`cpu` or `gpu`, default `cpu`).
`host-calls.jl` times the crossing from Julia into a compiled Reactant program apart from the model's own gradient, and ran on the versions in `results-multi/versions-bench-gpu.txt`.
`fit.jl` runs NUTS with EpiNow2's settings: four chains on four threads, 500 warmup and 500 kept draws each, a target acceptance of 0.9 and a maximum tree depth of 12.
The settings and the posterior summaries are in `sampling.jl`, which `multi-fit.jl` shares.
Each chain starts from the values EpiNow2 started its own chain from (`stan_inits.json`).
`WREN_SEED` sets the seed.
`WREN_RT` picks the Rt model (`gp`, the default, `rw1` or `rw7`), and the daily walk runs 1000 warmup and 2000 kept draws per chain, as its EpiNow2 fit does.
It writes summaries in the shapes of `epinow2/results/` to `results-wren/` (`results-rw1/` and `results-rw7/` for the random walks), with the device and backend in each filename, and a versions file naming the device.
`rt-swap-summary.jl` collects the fit time, effective sample size and sampler diagnostics of the six fits (three Rt models, EpiNow2 and Wren) in `results-wren/rt-swap-summary.csv`.
Its `predicted_cases` are posterior predictive draws from the same model, deconditioned and simulated at each posterior draw.
`wall_time_s` runs from the first chain's start to the finished chain.
It leaves out `prepare_s`, in which Wren prepares the gradient and Reactant compiles it, which every fit does again.

The delays are Wren's own `Gamma` and `LogNormal`.
On the CPU `wren-delays.jl` turns them into Distributions' types, which CensoredDistributions censors.
Under Reactant, which those types do not support, it has the closed forms for the censored masses itself.
`delay-grid.jl` checks the masses and their gradients against Distributions' types over the priors' tails.
Enzyme and ForwardDiff run on the CPU only.
Reactant writes its compilation cache to `~/.julia/scratchspaces`.

## Figures

The supplied CSVs reproduce every figure in the post.

```sh
julia --project=. plot.jl
julia --project=. plot.jl --dark
```

`plot.jl` writes light and dark SVGs (and `fit.png`, the social image) to the post folder.
It skips any figure whose results are missing.

## Many locations

`multi.jl` is the multi-location model.
It is `epinow2` with its `mixing_model` swapped for a mixing matrix, `K = (1 - m) I + m P`, with `P` proportionate to population and `m` estimated.
`multi-simulate.jl` simulates data from the model with known parameters and a fixed seed.

```sh
julia --project=. multi-simulate.jl 10
julia --project=. multi-check.jl
julia -t 4 --project=. multi-fit.jl enzyme
julia -t 1 --project=. multi-bench.jl all cpu
```

On a Linux machine with a CUDA GPU:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia -t 1 --project=. multi-bench.jl reactant gpu
julia -t 1 --project=. multi-fit.jl reactant gpu
MULTI_LOCATIONS=100 julia -t 1 --project=. multi-fit.jl reactant gpu
```

`multi-simulate.jl` writes the true parameters, Rt, infections and cases to `results-multi/`.
`multi-check.jl` checks that the model with one location is `epinow2` (log joint at five EpiNow2 posterior draws), Enzyme against ForwardDiff and Mooncake at ten locations, and Reactant on the CPU against Enzyme.
`multi-fit.jl` runs NUTS with EpiNow2's settings on simulated data, ten locations by default (`MULTI_LOCATIONS`), and writes the posterior against the truth, a recovery table, diagnostics, timing and versions, suffixed by locations, device and backend.
`multi-bench.jl` times the log density and its gradient at the true values as the number of locations grows (third argument, default `1,10,100,1000,3000`) and writes `results-multi/bench-DEVICE.csv`.
Each case runs in its own process and is stopped after ten minutes (`BENCH_LIMIT`), and one that fails or runs out of time keeps a row with the reason.
The CPU fits with Enzyme and the CPU scaling benchmark ran on the commits in their `versions-*.txt` files, with Julia 1.13.5.
`Project.toml` and `Manifest.toml` have since moved to the EpiAware and Wren commits of 31 December and Enzyme 0.13.244, with Julia 1.13.6.
The checks pass on them, and refits with the first seed take about the same time.
The random walks give the same draws as before.
The Gaussian process and ten locations give slightly different draws with the same summaries, up to sampling error, as Enzyme 0.13.244 rounds the last digit of some gradients differently.
A fit's time counts if the load average was below 8 when sampling started and below 10 when it ended, and otherwise the same seed was run again.
The GPU scaling benchmark ran on the same commits as the CPU one, with Julia 1.13.6 and `BENCH_LIMIT=20`.
Its arguments pick a backend (`enzyme`, `reactant` or `all`) and a device (`cpu` or `gpu`).
It times two versions of the seed: `coupled`, which grows at the rate of the mixed renewal, up to 1000 locations, and `independent`, which grows at each location's own rate, from 100.
The coupled rate comes from `growth`, whose derivative solves an (S + 1) × (S + 1) system, so it costs S³ and takes over the CPU time past a few hundred locations.

Reactant needs KernelAbstractions and CUDA.jl loaded, on the CPU too: ComposableRecurrences runs a traced loop over 32 or more locations as one kernel.
Wren's `AutoReactant` does not yet pass Reactant's `raise` options, which an Enzyme gradient through those kernels needs, so `reactant-raise.jl` redefines Wren's Reactant `VecModel` constructor with them.

## Tables

`tables.jl` writes the post's runtime tables to `../_tables/` from the results files.

```sh
julia --project=. tables.jl
```
