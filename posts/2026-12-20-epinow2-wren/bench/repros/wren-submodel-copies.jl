# Wren: `VecModel` drops the Enzyme copies of a model's own arguments that
# make no difference (`reduce_copies`), but not those of a submodel passed as
# an argument, whose arrays are then copied, with a shadow, on every
# gradient. `reduce_copies` on the submodel first avoids it.
# Wren.jl#458 head 567a28e.
using Wren, Wren.Dists, Enzyme, WrenCore
@wren function inner(ϕ)
    @iid η ~ Normal(0.0, 1.0) size = (1, size(ϕ, 1))
    return η * ϕ
end
@wren function outer(sub)
    f = (s ~ sub)
    @addloglikelihood -sum(abs2, f)
end
ϕ = randn(45, 120)   # 42 KiB
function kib(m)
    vm = VecModel(m, DEFAULT_AD)
    x = vm.sample
    lp_and_grad(vm, x)
    return round((@allocated lp_and_grad(vm, x)) / 1024; digits = 1)
end
sub = inner(ϕ)
println("submodel as passed:          ", kib(outer(sub)), " KiB per gradient")
println("submodel's copies reduced:   ",
    kib(outer(reduce_copies(sub, DEFAULT_AD; verbose = false))),
    " KiB per gradient")
println("the same model on its own:   ", kib(inner(ϕ)), " KiB per gradient")
