# Wren: an array inside a NamedTuple model argument makes Enzyme need runtime
# activity, which Wren then turns on silently; the same arrays as separate
# arguments do not. Wren from JuliaBayes/Wren.jl#458 (ed1d95f), Enzyme 0.13.220.
using Wren, Wren.Dists, Enzyme, WrenCore
WrenCore.set_auto_runtime_activity!(false)
@wren function nested(basis)
    σ ~ HalfNormal(0.0, 1.0)
    @iid η ~ Normal(0.0, 1.0) size = (1, length(basis.ω))
    return (η .* (σ .* basis.ω)') * basis.ϕ
end
@wren function split(ϕ, ω)
    σ ~ HalfNormal(0.0, 1.0)
    @iid η ~ Normal(0.0, 1.0) size = (1, length(ω))
    return (η .* (σ .* ω)') * ϕ
end
ϕ, ω = randn(45, 120), rand(45)
for (name, m) in ("nested" => nested((; ϕ, ω)), "split" => split(ϕ, ω))
    r = try
        string(VecModel(m, DEFAULT_AD).adtype)
    catch e
        first(Base.split(sprint(showerror, e), "\n"))
    end
    println(rpad(name, 8), r)
end
