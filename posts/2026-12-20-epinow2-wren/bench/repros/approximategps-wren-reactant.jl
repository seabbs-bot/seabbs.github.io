# The HSGP submodel written fully with ApproximateGPs.jl (basis and
# `spectral_weights`), in Wren, under Enzyme and Reactant (CPU backend).
# ApproximateGPs PR #163 (5904e18), KernelFunctions 0.11.2, Wren #458
# (ed1d95f), Enzyme 0.13.220, Reactant 0.2.318, Julia 1.13.5.
using Wren, Wren.Dists, Enzyme, Reactant, WrenCore
using ApproximateGPs, KernelFunctions
const points = collect(1.0:119.0)
const basis = HilbertSpaceBasis(HilbertSpaceApproximation(; m = 45, c = 2.589),
    points)
@wren function hsgp(ϕ)
    α ~ HalfNormal(0.0, 0.01)
    ρ ~ LogNormal(3.0, 0.3)
    @iid η ~ Normal(0.0, 1.0) size = (1, size(ϕ, 1))
    kernel = α^2 * with_lengthscale(Matern32Kernel(), ρ)
    f = (η .* spectral_weights(basis, kernel)') * ϕ
    @addloglikelihood -sum(abs2, f)
end
model = hsgp(permutedims(basis(points)))
Reactant.set_default_backend("cpu")
for (name, ad) in ("Enzyme" => DEFAULT_AD, "Reactant" => AutoReactant(DEFAULT_AD))
    r = try
        vm = VecModel(model, ad)
        lp, g = lp_and_grad(vm, vm.sample)
        "ok, lp = $lp ($(vm.adtype))"
    catch e
        first(split(sprint(showerror, e), "\n"))
    end
    println(rpad(name, 10), first(r, 300))
end
