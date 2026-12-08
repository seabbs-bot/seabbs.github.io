# Personal site

[![Build and deploy](https://github.com/seabbs/seabbs.github.io/actions/workflows/render-site.yaml/badge.svg)](https://github.com/seabbs/seabbs.github.io/actions/workflows/render-site.yaml)

The source for [samabbott.co.uk](https://samabbott.co.uk), built with [Quarto](https://quarto.org).

## What updates itself

The talks, analyses, software and research pages are built from files in `data/` that `scripts/fetch-data.jl` writes.
The site workflow runs it before every build and again every Monday, so the pages stay current without edits.

| Page | Source | To add something |
|---|---|---|
| Talks | Repos tagged with the `talk` topic. Title, description, date and preview image come from the deployed page's metadata. | Tag the repo with `talk`. Older talks and venues go in `data/talks-extra.yml`. |
| Analyses | Repos tagged with the `analysis` topic, plus `data/analyses-extra.yml`. Title, description and preview image come from the live site. Dates, stars, people and whether it updates itself on a schedule come from GitHub. | Tag the repo with `analysis`. Organisation repos, topics and better titles go in `data/analyses-extra.yml`. |
| Software | The package lists on [epinowcast.org](https://www.epinowcast.org/packages.html) and [epiaware.org](https://epiaware.org/packages/), plus `data/software-extra.yml`. Org packages show only if I have commits in them. Stars and releases come from GitHub. | Add it to the right org list, or to `data/software-extra.yml`. |
| Research | [OpenAlex](https://openalex.org/A5083613572), which follows my ORCID. | Nothing. Use `data/papers-extra.yml` to drop wrong matches or choose highlights. |

The bio (`data/timeline.yml`), current projects (`data/projects.yml`), groups (`data/orgs.yml`) and teaching (`data/teaching.yml`) are written by hand.
Every three months the site check workflow looks for things in these that may be out of date, such as talk and analysis repos that are not listed, projects with no recent commits, and new papers to check.
It keeps one open issue called "Site check" with what it found and a short list to read through by hand.

## Build locally

```sh
julia --project=scripts scripts/fetch-data.jl   # optional, refreshes data/
quarto preview
```

If a source cannot be reached the fetch keeps the last copy in `data/`, so the site still builds.

## Share images

`images/share-card.png` is the card shown when the site is shared, and `images/outbreak.gif` is the home page animation on its own.
Both are made from `_includes/nowcast.html`, so remake them after changing the animation or the intro:

```sh
./scripts/make-share-images.py
```

## Previews of pull requests

Each pull request opened by seabbs or seabbs-bot gets a preview at `https://samabbott.co.uk/pr-preview/pr-<number>/`, linked in a comment on the pull request.
The build runs without write access, and `.github/workflows/pr-preview.yaml` then publishes only the built pages.
A daily job removes previews of closed pull requests, and `robots.txt` keeps them out of search engines.
