# Write the machine, the devices and the versions of the key packages.
using TOML
using LinearAlgebra: BLAS

const PACKAGES = ["Wren", "WrenCore", "WrenDists", "WrenOpt",
    "ComposableRecurrences", "ComposableTimeSeries", "CensoredDistributions",
    "ReparameterisedDistributions", "ApproximateGPs", "Enzyme", "Reactant",
    "DynamicHMC", "FlexiChains"]

# `devices` names the Reactant devices, as
# `Reactant.XLA.device_kind.(Reactant.devices())`, or is empty without it.
function write_versions(path; devices = ())
    open(path, "w") do io
        println(io, "julia: ", VERSION, "  threads: ", Threads.nthreads(),
            "  BLAS threads: ", BLAS.get_num_threads())
        println(io, "cpu: ", Sys.cpu_info()[1].model, " (", Sys.CPU_THREADS,
            " logical), ", Sys.KERNEL, " ", Sys.ARCH)
        for d in devices
            println(io, "device: ", d)
        end
        manifest = TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))["deps"]
        for name in PACKAGES
            entry = only(manifest[name])
            rev = haskey(entry, "repo-rev") ? " ($(entry["repo-rev"]))" : ""
            println(io, name, ": ", entry["version"], rev)
        end
    end
end
