# Reproduce the figures

Run these commands from this folder with Julia 1.13.4. The scripts share
`model.jl`, the model shown in the post. The supplied CSVs reproduce all
three timing figures.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. gradients.jl
julia --project=. draw.jl
julia --project=. draw.jl --dark
julia --project=. plot.jl
julia --project=. plot.jl --dark
```

To collect new timings, run the Mac commands on the M4 Max and the CUDA command
on the RTX 2070. Copy the CUDA CSVs and version file back here before plotting.

```sh
julia -t 1 --project=. run.jl mac cpu
julia -t 1 --project=. run.jl mac cpu32
julia -t 12 --project=. run.jl mac cpu32-threaded
julia -t 1 --project=. run.jl mac cpu32 4
julia -t 3 --project=. run.jl mac cpu32-threaded 4
julia -t 1 --project=. run.jl mac metal
julia -t 1 --project=. run.jl gpu cuda
```

The runner writes timing, correctness and version files. Four BLAS threads add
`-blas4` to the filenames. Timings exclude preparation and compilation. On the
Mac, Reactant loads CUDA.jl for kernel compilation and executes on the CPU.
The runner passes the contact matrix as an input when it exceeds Reactant's
embedded-constant limit.

By default the runner uses 100 days and varies the number of strata up to
10,000. Set `RECURRENCES_DAYS` and a comma-separated `RECURRENCES_STRATA` to
time other sizes. These runs get their own filenames.

`results-horizons.csv` contains the 100-, 200- and 400-day timings at
1,000 strata.
