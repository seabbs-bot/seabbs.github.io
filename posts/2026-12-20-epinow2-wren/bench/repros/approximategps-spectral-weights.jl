# Minimal reproducer: ApproximateGPs' `spectral_weights` under Enzyme and
# Reactant. ApproximateGPs from PR #163 (5904e18), KernelFunctions 0.11.2,
# Enzyme 0.13.220, Reactant 0.2.318, Julia 1.13.5.
using ApproximateGPs, KernelFunctions, Enzyme, Reactant, ForwardDiff
const x = collect(1.0:119.0)
const basis = HilbertSpaceBasis(HilbertSpaceApproximation(; m = 45, c = 2.589), x)
const Φ = basis(x)                 # 119 × 45, fixed
const ω = vec(basis.Ω)
kernel(α, ρ) = α^2 * with_lengthscale(Matern32Kernel(), ρ)
w_api(α, ρ) = spectral_weights(basis, kernel(α, ρ))
# The length scale and magnitude applied by hand, so the kernel is fixed.
w_unscaled(α, ρ) = map(o -> α * sqrt(ρ * spectral_density(Matern32Kernel(), [ρ * o])), ω)
# Workaround: the basis from ApproximateGPs, the weights in closed form.
w_closed(α, ρ) = 2α .* (√3 / ρ)^1.5 ./ (3 / ρ^2 .+ ω .^ 2)
f_api(α, ρ) = sum(abs2, Φ * w_api(α, ρ))
f_unscaled(α, ρ) = sum(abs2, Φ * w_unscaled(α, ρ))
f_closed(α, ρ) = sum(abs2, Φ * w_closed(α, ρ))
α, ρ = 0.05, 20.0
for f in (f_api, f_unscaled, f_closed)
    println("== ", f)
    g_fd = ForwardDiff.gradient(θ -> f(θ...), [α, ρ])
    for mode in (Reverse, set_runtime_activity(Reverse))
        try
            g = collect(Enzyme.gradient(mode, f, α, ρ))
            println("Enzyme runtime_activity=$(Enzyme.runtime_activity(mode)): ",
                "max rel err vs ForwardDiff ", maximum(abs.(g .- g_fd) ./ abs.(g_fd)))
        catch e
            println("Enzyme runtime_activity=$(Enzyme.runtime_activity(mode)) failed: ",
                first(split(sprint(showerror, e), "\n")))
        end
    end
    Reactant.set_default_backend("cpu")
    αr, ρr = ConcreteRNumber(α), ConcreteRNumber(ρ)
    try
        c = @compile f(αr, ρr)
        println("Reactant value ", Float64(c(αr, ρr)), " vs ", f(α, ρ))
        gfun(a, r) = Enzyme.gradient(Reverse, f, a, r)
        cg = @compile gfun(αr, ρr)
        println("Reactant grad ", Float64.(collect(cg(αr, ρr))), " vs ForwardDiff ", g_fd)
    catch e
        println("Reactant failed: ", first(split(sprint(showerror, e), "\n")))
    end
end
println("closed form vs spectral_weights: ",
    maximum(abs.(w_closed(α, ρ) .- w_api(α, ρ)) ./ w_api(α, ρ)))
