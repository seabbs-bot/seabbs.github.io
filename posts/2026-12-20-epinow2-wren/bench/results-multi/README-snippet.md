## Many locations

`multi.jl` is the multi-location model.
It reuses the submodels of `model.jl` and adds a mixing matrix, `K = (1 - m) I + m P`, with `P` proportionate to population and `m` estimated.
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
`multi-check.jl` checks that the model with one location is `epinow2` (log joint at five EpiNow2 posterior draws), Enzyme against ForwardDiff at ten locations, and Reactant on the CPU against Enzyme.
`multi-fit.jl` runs NUTS with EpiNow2's settings on simulated data with the closed-form delays, ten locations by default (`MULTI_LOCATIONS`), and writes the posterior against the truth, a recovery table, diagnostics, timing and versions, suffixed by locations, device and backend.
`multi-bench.jl` times the log density and its gradient at the true values as the number of locations grows (third argument, default `1,10,100,1000,3000`) and writes `results-multi/bench-DEVICE.csv`.
Its arguments pick a backend (`enzyme`, `reactant` or `all`) and a device (`cpu` or `gpu`).
It times two versions of the seed: `coupled`, which grows at the rate of the mixed renewal, up to 1000 locations, and `independent`, which grows at each location's own rate, from 100.
The coupled rate comes from `growth`, whose derivative solves an (S + 1) × (S + 1) system, so it costs S³ and takes over the CPU time past a few hundred locations.

Reactant needs KernelAbstractions and CUDA.jl loaded, on the CPU too: ComposableRecurrences runs a traced loop over 32 or more locations as one kernel.
Wren's `AutoReactant` does not yet pass Reactant's `raise` options, which an Enzyme gradient through those kernels needs, so `reactant-raise.jl` redefines Wren's Reactant `VecModel` constructor with them.
