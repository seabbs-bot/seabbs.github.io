# WrenOpt: optimising a model whose observation has a custom `logdensityof`
# (traced by WrenOpt into a DensitySum) makes Enzyme need runtime activity;
# the model as written does not. Wren/WrenOpt from JuliaBayes/Wren.jl#458
# (ed1d95f), Enzyme 0.13.220, Julia 1.13.5.
using Wren, Wren.Dists, WrenOpt, WrenCore, Enzyme
using SpecialFunctions: loggamma
WrenCore.set_auto_runtime_activity!(false)
struct NegativeBinomial2{M, P}
    μ::M
    φ::P
end
function Wren.logdensityof(d::NegativeBinomial2, y)
    (; μ, φ) = d
    return sum(@. loggamma(y + φ) - loggamma(φ) - loggamma(y + 1) +
        φ * (log(φ) - log(φ + μ)) + y * (log(μ) - log(φ + μ)))
end
@wren function negative_binomial(expected)
    dispersion ~ HalfNormal(0.0, 0.25)
    cases ~ NegativeBinomial2(expected, inv(dispersion^2))
    return cases
end
model = negative_binomial(fill(100.0, 1, 120)) | (cases = rand(50.0:150.0, 1, 120),)
for (name, m) in ("plain" => model, "optimised" => optimize_model(model))
    r = try
        string(VecModel(m, DEFAULT_AD).adtype)
    catch e
        first(split(sprint(showerror, e), "\n"))
    end
    println(rpad(name, 10), r)
end
