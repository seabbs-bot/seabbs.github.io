# Personal site

[![Build and deploy](https://github.com/seabbs/seabbs.github.io/actions/workflows/render-site.yaml/badge.svg)](https://github.com/seabbs/seabbs.github.io/actions/workflows/render-site.yaml)

The source for [samabbott.co.uk](https://samabbott.co.uk), built with [Quarto](https://quarto.org).

## What updates itself

The talks, software and research pages are built from files in `data/` that `scripts/fetch-data.jl` writes.
The site workflow runs it before every build and again every Monday, so the pages stay current without edits.

| Page | Source | To add something |
|---|---|---|
| Talks | Repos tagged with the `talk` topic. Title, description, date and preview image come from the deployed page's metadata. | Tag the repo with `talk`. Older talks and venues go in `data/talks-extra.yml`. |
| Software | The package lists on [epinowcast.org](https://www.epinowcast.org/packages.html) and [epiaware.org](https://epiaware.org/packages/), plus `data/software-extra.yml`. Org packages show only if I have commits in them. Stars and releases come from GitHub. | Add it to the right org list, or to `data/software-extra.yml`. |
| Research | [OpenAlex](https://openalex.org/A5083613572), which follows my ORCID. | Nothing. Use `data/papers-extra.yml` to drop wrong matches or choose highlights. |

The current projects (`data/projects.yml`) and organisations (`data/orgs.yml`) are written by hand.

## Build locally

```sh
julia --project=scripts scripts/fetch-data.jl   # optional, refreshes data/
quarto preview
```

If a source cannot be reached the fetch keeps the last copy in `data/`, so the site still builds.
