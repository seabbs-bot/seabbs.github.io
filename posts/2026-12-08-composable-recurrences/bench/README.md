Benchmarks of `example.jl`, a renewal and reporting delay over many strata, for the post.
Install with `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
On a CPU run `julia -t 1 --project=. run.jl <machine> cpu`, and on an NVIDIA GPU `julia -t 1 --project=. run.jl <machine> gpu` (Float32).
Each run writes `results-`, `checks-` and `versions-<machine>-<device>` files here.
`julia --project=. plot.jl` reads every `results-*.csv` and writes `figure.png`.
