include("model.jl")
include("theme.jl")
using Random, AlgebraOfGraphics, DataFrames

# One draw from the model for four strata over 100 days.
strata, days = 4, 100
model = build_model(model_inputs(strata, days))
rng = Xoshiro(3)
params = (;
    innovations = 0.06 .* randn(rng, strata, days),
    ar_coefficient = 0.9, initial_log_R = fill(0.2, strata, 1),
)
run = run_model(params, model)

# Apportion infections after depletion by the contributions of local
# transmission and imports to the pressure before depletion.
from_earlier = pressure(model.renewal, run.infections; history = run.seed)
instantaneous_R = exp.(run.log_R)
potential_infections = instantaneous_R .* from_earlier .+ model.imports
effective_R = instantaneous_R .* (run.infections ./ potential_infections)
reports = rand.(rng, Poisson.(run.expected))

# Put all series in long form, with a panel for each measure and stratum.
stratum_labels = ["Stratum $i" for i in 1:strata]
measures = ("Reproduction number", "Infections", "Reports")
function series_data(measure, series, values)
    return DataFrame(
        day = repeat(1:days; inner = strata),
        stratum = repeat(stratum_labels, days),
        measure = fill(measure, strata * days),
        series = fill(series, strata * days),
        value = vec(values),
    )
end
paths = vcat(
    series_data("Reproduction number", "Instantaneous", instantaneous_R),
    series_data("Reproduction number", "Effective (adjusted for depletion)", effective_R),
    series_data("Reports", "Expected reports", run.expected),
)
infections = series_data("Infections", "Infections", run.infections)
observed = series_data("Reports", "Reports", reports)
threshold = DataFrame(stratum = stratum_labels, measure = "Reproduction number", value = 1)

panels = mapping(row = :measure => sorter(measures...), col = :stratum)
position = mapping(:day => "Day", :value => "")
colour = mapping(color = :series => "")
layers = panels * (
    data(threshold) * mapping(:value => "") * visual(HLines; color = (ink, 0.3), linestyle = :dash) +
    data(infections) * position * visual(Lines; color = brick) +
    data(paths) * position * colour * visual(Lines) +
    data(observed) * position * colour * visual(Scatter; markersize = 5)
)
palette = [
    "Instantaneous" => (slate, 0.45),
    "Effective (adjusted for depletion)" => slate,
    "Expected reports" => (ink, 0.45),
    "Reports" => teal,
]
figure = draw(layers, scales(Color = (; palette, categories = first.(palette)));
    figure = (; size = (960, 640)),
    axis = (; xticks = [1, 50, 100]),
    facet = (; linkxaxes = :all, linkyaxes = :rowwise),
    legend = (; position = :bottom, framevisible = false))
save_figure("draw", figure)
