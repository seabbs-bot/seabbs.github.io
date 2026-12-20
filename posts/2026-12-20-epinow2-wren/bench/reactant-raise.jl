# A workaround while Wren's `AutoReactant` compiles with Reactant's default
# options. ComposableRecurrences runs a traced loop over 32 or more strata
# as one KernelAbstractions kernel, which Reactant compiles through CUDA.jl
# on the CPU too, and Enzyme can only differentiate those kernels once
# Reactant raises them to array operations (`raise = true raise_first =
# true`). Without the kernels the loop is written out per stratum, and past
# about 100 strata the program runs out of Reactant's 10,000 unique names.
#
# This redefines Wren's Reactant `VecModel` constructor with those options,
# taking its source from the installed WrenCore so nothing else changes.
using Reactant, Enzyme, KernelAbstractions, CUDA

let ext = Base.get_extension(WrenCore, :WrenCoreReactantExt),
        src = read(joinpath(pkgdir(WrenCore), "ext", "WrenCoreReactantExt",
            "vecmodel.jl"), String)
    a = findfirst("function WrenCore.VecModel(", src)
    b = findnext("\nend\n", src, last(a))
    raised = "Reactant.@compile raise = true raise_first = true "
    body = replace(src[first(a):last(b)],
        "Reactant.@compile lp_func" => raised * "lp_func",
        "Reactant.@compile value_and_gradient_at" =>
            raised * "value_and_gradient_at")
    count(raised, body) == 2 ||
        error("WrenCore's Reactant VecModel changed; update this workaround")
    Core.eval(ext, Meta.parse(body))
end
