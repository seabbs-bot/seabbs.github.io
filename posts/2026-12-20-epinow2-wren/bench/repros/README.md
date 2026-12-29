# Open problems for the ecosystem packages

Reproducers for what still slows or blocks the EpiNow2 model in `../model.jl`.
Each script has its output beside it.
Run them with `julia --project=.. <script>.jl`; the versions are in `../Manifest.toml`.
This is work in progress, and none of these are filed as issues unless linked.

## Where the time goes

One log density and gradient of the Gaussian process model takes about 25 µs at best and 31 µs on average on a quiet machine, and about 40 µs inside NUTS with four chains.
Those times are with a fixed population and delays we wrote in closed form.
The model now has a prior on the population, and its delays go through CensoredDistributions on the CPU and the closed forms in `../wren-delays.jl` under Reactant.
Its own times are still to be measured on a quiet machine.
It took about 51, 60 and 94 µs before the delays, the negative binomial and the basis copies were fixed.
EpiNow2's Stan model takes 46 to 52 µs at best through BridgeStan.
A version of the whole model written by hand takes 8 to 10 µs, so there is still room.
The CPU fits with Enzyme in `../results-*` are from after these changes, and the Reactant fits and the benchmark tables are from before them.

The `gradient-*.jl` scripts measured the older model, so run them at commit 8028816.

| Script | What it measures |
|---|---|
| `gradient-nuts.jl` | Gradients per second in a loop, in one chain and in four |
| `gradient-runtime-activity.jl` | The gradient with and without Enzyme's runtime activity (about 10%) |
| `gradient-allocations.jl` | Allocations in one gradient by type |

## By package

| Package | Problem | Script | Status |
|---|---|---|---|
| ComposableRecurrences | The transpose of a `Convolution` on a constant `Fill` series does not trace under Reactant | `cr-fill-transpose-reactant.jl` | Fixed on dev 2d9fd995 |
| ComposableRecurrences | A `Depletion` with a constant population needs runtime activity | `cr-depletion-runtime-activity.jl` | Works on dev 2d9fd995 (EpiAware/ComposableRecurrences.jl#1200) |
| Wren | An array inside a `NamedTuple` argument needs runtime activity | `wren-namedtuple-arg.jl` | Open on Enzyme 0.13.242, avoided here with separate arguments |
| WrenOpt | A custom density it traces needs runtime activity | `wrenopt-custom-density-runtime-activity.jl` | Open on Enzyme 0.13.242 |
| ApproximateGPs, KernelFunctions | `spectral_weights` needs runtime activity under Enzyme and does not trace under Reactant | `approximategps-spectral-weights.jl`, `approximategps-spectral-weights-pinpoint.jl`, `approximategps-wren-reactant.jl` | Open, avoided here with ComposableTimeSeries' `HSGP` |
| CensoredDistributions, ConvolvedDistributions | Distributions' `LogNormal` and `Gamma` reject traced numbers, but a small type of our own with a `partial_expectation` and a `convolved_cdf` method traces, with the right gradient | `cd-duck-type-reactant.jl`, `cd-gamma-duck-type-reactant.jl` | Works for both, with a gamma that brings its own incomplete gamma. WrenOpt's delays extension does not take these types |
| ComposableRecurrences | `delay_masses(d, n)` gives the fixed censoring window the delay's number type, so a traced delay fails at `Uniform`; passing a delay already censored with a `Float64` window works | `cd-duck-type-reactant.jl` | Open, seen on dev bddaf30 |
| ComposableRecurrences | `growth` for one stratum misses its fast route when the kernel is a plain vector, 1.3 µs and 200 allocations against 0.15 µs and 3 | `cr-growth-vector-kernel.jl` | Open, seen on dev bddaf30 |
| ReproductionNumber | `Incidence` rejects a traced generation time, as `_gt_recurrence` takes only `AbstractVector{<:Real}` | `rn-incidence-reactant.jl` | Fixed on 67158379 |
| Wren | `reduce_copies` skips the arguments of a submodel passed as an argument, so they are copied on every gradient, 98.7 KiB against 2.6 KiB | `wren-submodel-copies.jl` | Open, and the model no longer meets it, as ComposableTimeSeries' `HSGP` block shares its basis between copies |
| Enzyme | On Julia 1.13 the gradient of the model does not compile once DataFrames is loaded, unless Reactant is loaded too | EnzymeAD/Enzyme.jl#4341 | Open on Enzyme 0.13.242, with a fix in EnzymeAD/Enzyme.jl#4342; the fit scripts load DataFrames after the fit |
| ComposableTimeSeries | `to_wren` takes only Distributions.jl priors, so a block given to a Wren model does not run under Reactant | EpiAware/ComposableTimeSeries.jl#182 | Open on 6ec3d4c5, avoided here with our own submodels |
| ComposableRecurrences | `growth` for a `PerStratum` kernel infers as `Any` once Reactant is loaded, which brings back runtime activity | `cr-growth-inference-reactant.jl` | Open, seen on dev bddaf30 |
| ComposableRecurrences | `growth` with a value per location compiles ever more slowly under Reactant as locations grow, since #1203 | `cr-growth-reactant-compile-time.jl` | Open, still slow on dev c84d9c8d (130 s at 400 locations) |
| Enzyme, ComposableTimeSeries | Enzyme could not `deepcopy` a type marked inactive, so an `HSGP` could not be a Wren model argument at ComposableTimeSeries c81b3d7 | `enzyme-deepcopy-inactive-type.jl` | On Enzyme 0.13.242 it asks for runtime activity in place of the old error; no longer met here, as a copy of an `HSGP` now shares its basis |
| ComposableRecurrences | `growth` for one location ignores a scaled coupling such as `2I` with a one-row `PerStratum` kernel, so its rate is wrong with no error | `cr-growth-scaled-coupling.jl` | Fixed on dev c84d9c8d |
