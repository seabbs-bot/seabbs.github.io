# Open problems for the ecosystem packages

Reproducers for what still slows or blocks the EpiNow2 model in `../model.jl`.
Each script has its output beside it.
Run them with `julia --project=.. <script>.jl`; the versions are in `../Manifest.toml`.
This is work in progress, and none of these are filed as issues unless linked.

## Where the time goes

One log density and gradient takes 40 to 54 µs at best, about 70 µs on average in a loop, and about 100 µs inside NUTS with four chains.
It allocates about 184 KiB, and garbage collection takes 9 to 18% of the time across these runs.
These loop and NUTS numbers are from ComposableRecurrences 27f1a77.
The `gradient-*.jl` scripts were written for the model at commit 8028816, before the basis moved to its own argument, so run them there.

| Script | What it measures |
|---|---|
| `gradient-nuts.jl` | Gradients per second in a loop, in one chain and in four |
| `gradient-runtime-activity.jl` | The gradient with and without Enzyme's runtime activity (about 10%) |
| `gradient-allocations.jl` | Allocations in one gradient by type |

`../results-wren/bench-cpu.csv` has the current benchmark on ComposableRecurrences 029980f.
With WrenOpt, the CensoredDistributions delays (40 µs) now beat our closed form ones (54 µs).

## By package

| Package | Problem | Script | Status |
|---|---|---|---|
| ComposableRecurrences | The transpose of a `Convolution` on a constant `Fill` series does not trace under Reactant | `cr-fill-transpose-reactant.jl` | Open, seen on dev 029980f |
| ComposableRecurrences | A `Depletion` with a constant population needs runtime activity | `cr-depletion-runtime-activity.jl` | EpiAware/ComposableRecurrences.jl#1200, fixed on dev by #1213, not yet retested here |
| Wren | An array inside a `NamedTuple` argument needs runtime activity | `wren-namedtuple-arg.jl` | Open, avoided here with separate arguments |
| WrenOpt | A custom density it traces needs runtime activity | `wrenopt-custom-density-runtime-activity.jl` | Open |
| ApproximateGPs, KernelFunctions | `spectral_weights` needs runtime activity under Enzyme and does not trace under Reactant | `approximategps-spectral-weights.jl`, `approximategps-spectral-weights-pinpoint.jl`, `approximategps-wren-reactant.jl` | Open, avoided here with ComposableTimeSeries' `HSGP` |
| CensoredDistributions, ConvolvedDistributions | Distributions' `LogNormal` and `Gamma` reject traced numbers, but a small type of our own with a `partial_expectation` and a `convolved_cdf` method traces, with the right gradient | `cd-duck-type-reactant.jl` | Works for a log normal, a gamma still needs a traceable incomplete gamma |
| ComposableRecurrences | `delay_masses(d, n)` gives the fixed censoring window the delay's number type, so a traced delay fails at `Uniform`; passing a delay already censored with a `Float64` window works | `cd-duck-type-reactant.jl` | Open, seen on dev bddaf30 |

## Being looked at

- Which rules allocate the dual numbers seen in the gradient. They may come from our own closed form delay rule.
- What the step's gradient costs by each route: ComposableRecurrences' own forward-mode pass, a written `step_pullback`, or the user's backend through the plain loop (`NoAdjoint`).
- Each piece of the model timed against EpiNow2's Stan functions.
