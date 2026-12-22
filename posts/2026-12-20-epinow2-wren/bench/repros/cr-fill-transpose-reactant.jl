# ComposableRecurrences #1204: the transpose of a convolution applied to a
# constant `Fill` series does not trace under Reactant (scalar indexing in
# the FillArrays extension's comprehension), while the same call on an array
# of ones does. CR dev 029980f, Reactant 0.2.318, FillArrays 1.19.0,
# Julia 1.13.5.
using ComposableRecurrences, FillArrays, Reactant
Reactant.set_default_backend("cpu")
p = let w = exp.(-(0:10) ./ 3); w ./ sum(w) end
with_ones(p) = sum(Convolution(p)'(ones(1, 120)))
with_fill(p) = sum(Convolution(p)'(Fill(1.0, 1, 120)))
println("host: ", with_ones(p) ≈ with_fill(p))
rp = Reactant.to_rarray(p)
for f in (with_ones, with_fill)
    r = try
        Float64(@jit(f(rp))) ≈ f(p) ? "ok" : "wrong value"
    catch e
        first(split(sprint(showerror, e), "\n"))
    end
    println(rpad(string(f), 10), r)
end
