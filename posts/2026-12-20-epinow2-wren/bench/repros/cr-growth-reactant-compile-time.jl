# `growth` with one value per location takes far longer to compile under
# Reactant as the number of locations grows. Value on the CPU: 0.4 s at 400
# locations on CR 27f1a77, 146 s on dev db9ecff9 (5 s at 100, 13.5 s at 200),
# and the same on bddaf30 and 745f9d9. A stack trace at 1000 locations is in
# `_fixed` (ext/ComposableRecurrencesReactantExt.jl:514) called by `_scale_of`
# (growth.jl:305): `ignore_derivatives` on a vector of traced numbers joins
# them with one `vcat` of as many arguments. It starts at the merge of #1203
# (02b0b182; its parent 55383200 is fast), which changed `_log_scale` from
# `map` to a comprehension. Run: julia --project=<env> this.jl
using ComposableRecurrences, Enzyme, Reactant; using LinearAlgebra: I
using ComposableRecurrences: growth
Reactant.set_default_backend("cpu")
f(p,g)=sum(growth(Recurrence(g; coupling=I), PerStratum(p)).rate)
gr(p,g)=Enzyme.gradient(Reverse,f,p,Const(g))[1]
g=[.2,.3,.3,.2]
for S in (10,100,200,400)
 p=collect(range(1.0,1.3;length=S)); rp,rg=Reactant.to_rarray(p),Reactant.to_rarray(g)
 t=@elapsed v=@jit f(rp,rg); t2=@elapsed G=@jit gr(rp,rg)
 println("S ",S," value ",round(t;digits=1)," s grad ",round(t2;digits=1)," s  ok ",isapprox(Float64(v),f(p,g);rtol=1e-8)); flush(stdout)
end
