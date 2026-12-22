# Which part of `spectral_weights` needs Enzyme's runtime activity?
using ApproximateGPs, KernelFunctions, Enzyme
const x = collect(1.0:119.0)
const basis = HilbertSpaceBasis(HilbertSpaceApproximation(; m = 45, c = 2.589), x)
const ω = vec(basis.Ω)
kernel(α, ρ) = α^2 * with_lengthscale(Matern32Kernel(), ρ)
tests = (
    # the active kernel, mapped over a plain vector of frequencies
    kernel_map = (α, ρ) -> sum(map(o -> sqrt(spectral_density(kernel(α, ρ), [o])), ω)),
    # a fixed kernel, comprehension over eachrow(Ω) as spectral_weights does
    eachrow_fixed_kernel = (α, ρ) -> α * ρ * sum([sqrt(spectral_density(Matern32Kernel(), o))
        for o in eachrow(basis.Ω)]),
    # active scale only, eachrow comprehension
    eachrow_scaled = (α, ρ) -> sum([sqrt(spectral_density(α^2 * Matern32Kernel(), o))
        for o in eachrow(basis.Ω)]),
    eachrow_lengthscale = (α, ρ) -> sum([sqrt(spectral_density(with_lengthscale(Matern32Kernel(), ρ), o))
        for o in eachrow(basis.Ω)]),
    eachrow_both = (α, ρ) -> sum([sqrt(spectral_density(kernel(α, ρ), o))
        for o in eachrow(basis.Ω)]),
    spectral_weights = (α, ρ) -> sum(spectral_weights(basis, kernel(α, ρ))),
    spectral_weights_scaled = (α, ρ) -> sum(spectral_weights(basis, α^2 * Matern32Kernel())),
    spectral_weights_lengthscale = (α, ρ) -> sum(spectral_weights(basis, with_lengthscale(Matern32Kernel(), ρ))),
)
for (name, f) in pairs(tests)
    r = try
        Enzyme.gradient(Reverse, f, 0.05, 20.0); "ok"
    catch e
        first(split(sprint(showerror, e), "\n"))
    end
    println(rpad(name, 22), r)
end
