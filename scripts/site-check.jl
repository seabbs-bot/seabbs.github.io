# Look for hand-written parts of the site that may be out of date.
#
# Usage:
#     julia --project=scripts scripts/site-check.jl [output.md]
#
# Writes a Markdown checklist to output.md (default site-check.md), with
# what the automatic checks found and a list to read through by hand.
# The site-check workflow turns the file into a single issue. Run scripts/fetch-data.jl papers first so
# the paper check sees the latest list.

using Dates
using Downloads
using JSON
using YAML

const ROOT = dirname(@__DIR__)
const DATA = joinpath(ROOT, "data")
const USER = "seabbs"
const UA = "samabbott.co.uk site check"
const STALE_DAYS = 120
const NEW_PAPER_DAYS = 45
const TALK_WORDS = r"talk|slides|presentation|seminar|keynote|webinar|lecture"i
const ANALYSIS_WORDS =
    r"analys|report|dashboard|estimat|forecast|nowcast|evaluat|experiment|outbreak"i

function token()
    haskey(ENV, "GITHUB_TOKEN") && return ENV["GITHUB_TOKEN"]
    try
        t = strip(read(`gh auth token`, String))
        return isempty(t) ? nothing : t
    catch
        return nothing
    end
end

const TOKEN = token()

function gh(path)
    headers = ["User-Agent" => UA, "Accept" => "application/vnd.github+json"]
    TOKEN === nothing || push!(headers, "Authorization" => "Bearer $TOKEN")
    io = IOBuffer()
    Downloads.download("https://api.github.com/$path", io; headers, timeout = 30)
    return JSON.parse(String(take!(io)))
end

function repos(owner; kind = "users")
    out = Any[]
    for page in 1:10
        batch = gh("$kind/$owner/repos?per_page=100&page=$page")
        append!(out, batch)
        length(batch) < 100 && break
    end
    return out
end

load(name) = something(YAML.load_file(joinpath(DATA, name)), Dict())
val(d, k, default = nothing) = something(get(d, k, nothing), Some(default))
days_since(stamp) = (today() - Date(first(stamp, 10))).value

"Talk-like repos with a live site that the talks page does not list."
function missing_talks()
    talks = load("talks.yml")
    extra = load("talks-extra.yml")
    known = Set(String[val(t, "repo", "") for t in talks])
    union!(known, val(extra, "repos", String[]))
    union!(known, val(extra, "not-talks", String[]))
    out = String[]
    for r in repos(USER)
        name = r["full_name"]
        (r["fork"] || r["archived"] || name in known) && continue
        r["has_pages"] || continue
        desc = something(r["description"], "")
        occursin(TALK_WORDS, desc) || occursin(TALK_WORDS, r["name"]) || continue
        push!(out, "[$name](https://github.com/$name): $desc")
    end
    return out
end

"""
Analysis-like repos with a live site that the analyses page does not list.
Repos on the talks and software pages are left out.
"""
function missing_analyses()
    extra = load("analyses-extra.yml")
    known = Set(String[val(a, "repo", "") for a in load("analyses.yml")])
    for list in (val(extra, "repos", String[]), val(extra, "skip", String[]),
        val(extra, "not-analyses", String[]))
        union!(known, list)
    end
    for file in ("talks.yml", "software.yml")
        union!(known, String[val(i, "repo", "") for i in load(file)])
    end
    out = String[]
    for r in repos(USER)
        name = r["full_name"]
        (r["fork"] || r["archived"] || name in known) && continue
        r["has_pages"] || continue
        desc = something(r["description"], "")
        occursin(ANALYSIS_WORDS, desc) || occursin(ANALYSIS_WORDS, r["name"]) ||
            continue
        push!(out, "[$name](https://github.com/$name): $desc")
    end
    return out
end

"nfidd course repos with a site that the teaching page does not link."
function missing_teaching()
    teaching = load("teaching.yml")
    paths = join([val(t, "path", "") for t in teaching], " ")
    out = String[]
    for r in repos("nfidd"; kind = "orgs")
        (r["fork"] || r["archived"] || !r["has_pages"]) && continue
        r["name"] == "nfidd.github.io" && continue
        occursin("nfidd.github.io/$(r["name"])/", paths) && continue
        push!(out, "[nfidd/$(r["name"])](https://nfidd.github.io/$(r["name"])/): " *
                   something(r["description"], ""))
    end
    return out
end

"The GitHub repos behind a project, from its links and site addresses."
function project_repos(project)
    urls = vcat(val(project, "path", ""),
        [val(l, "href", "") for l in val(project, "links", [])])
    out = String[]
    for u in urls
        m = match(r"github\.com/([^/]+/[^/#?]+)", u)
        m === nothing || (push!(out, m[1]); continue)
        m = match(r"samabbott\.co\.uk/([^/]+)/?", u)
        m === nothing || (push!(out, "seabbs/$(m[1])"); continue)
        m = match(r"epiforecasts\.io/([^/]+)/?", u)
        m === nothing || push!(out, "epiforecasts/$(m[1])")
    end
    return unique(out)
end

"Current projects where none of the linked repos has changed for a while."
function stale_projects()
    out = String[]
    for p in load("projects.yml")
        ages = Pair{String, Int}[]
        for repo in project_repos(p)
            info = try
                gh("repos/$repo")
            catch
                continue
            end
            push!(ages, repo => days_since(info["pushed_at"]))
        end
        isempty(ages) && continue
        repo, age = ages[argmin(last.(ages))]
        age > STALE_DAYS &&
            push!(out, "$(p["title"]) ([$repo](https://github.com/$repo)): no commits for $age days")
    end
    return out
end

const MONTHS = Dict(monthname(m) => m for m in 1:12)

"Bio lines that name a month and year that has now passed."
function dated_roles()
    out = String[]
    for step in load("timeline.yml")
        # Only the current role can go out of date.
        occursin("now", val(step, "when", "")) || continue
        for role in val(step, "roles", [])
            text = val(role, "text", "")
            for m in eachmatch(r"\b(until|from) (\w+) (\d{4})\b", text)
                haskey(MONTHS, m[2]) || continue
                when = Date(parse(Int, m[3]), MONTHS[m[2]])
                if m[1] == "until" && today() > lastdayofmonth(when)
                    push!(out, "$(role["name"]): ended $(m[2]) $(m[3]), " *
                               "so this may belong in an earlier entry")
                elseif m[1] == "from" && today() >= when
                    push!(out, "$(role["name"]): started $(m[2]) $(m[3]), " *
                               "so \"from $(m[2]) $(m[3])\" can go")
                end
            end
        end
    end
    return out
end

"Papers OpenAlex dated in the last few weeks, to check they are mine."
function new_papers()
    out = String[]
    for p in load("papers.yml")
        val(p, "kind", "") == "summary" && continue
        day = val(p, "day", nothing)
        day === nothing && continue
        days_since(string(day)) <= NEW_PAPER_DAYS || continue
        push!(out, "[$(p["title"])]($(p["path"])), $(val(p, "venue", p["type"]))")
    end
    return out
end

"""
Data the last fetch could not get, from what scripts/fetch-data.jl wrote.
Stars over time and code mentions need the PUBLIC_TOKEN secret.
"""
function missing_data()
    out = String[]
    has(file, key) = any(x -> haskey(x, key), load(file))
    token_hint = "add a personal access token with no scopes as the " *
                 "`PUBLIC_TOKEN` repository secret, or renew it if it has expired"
    if !has("software.yml", "star-months") && !has("analyses.yml", "star-months")
        push!(out, "Stars over time charts are missing: $token_hint")
    end
    summary = first(filter(x -> val(x, "kind", "") == "summary", load("software.yml")))
    haskey(summary, "mentions") ||
        push!(out, "Code mentions on the software page are missing: $token_hint")
    for (key, what) in [("download-months", "CRAN downloads over time"),
        ("dependents", "Used-by counts on the software page")]
        has("software.yml", key) || push!(out, "$what are missing: check the " *
            "warnings in the last \"Build and deploy website\" run")
    end
    return out
end

function section(io, title, items, hint)
    isempty(items) && return 0
    println(io, "## $title\n")
    println(io, hint, "\n")
    foreach(i -> println(io, "- [ ] ", i), items)
    println(io)
    return length(items)
end

function main(args)
    file = isempty(args) ? joinpath(ROOT, "site-check.md") : args[1]
    io = IOBuffer()
    n = 0
    checks = [
        ("Talks not on the site", missing_talks,
         "Add the `talk` topic to the repo, or list it under `not-talks` in `data/talks-extra.yml`."),
        ("Analyses not on the site", missing_analyses,
         "Add the `analysis` topic to the repo, or list it under `not-analyses` in `data/analyses-extra.yml`."),
        ("Courses not on the teaching page", missing_teaching,
         "Add to `data/teaching.yml` if I taught on it."),
        ("Projects that may have finished", stale_projects,
         "Drop from `data/projects.yml` if no longer current."),
        ("Bio lines with passed dates", dated_roles,
         "Update `data/timeline.yml`."),
        ("Data the site could not fetch", missing_data,
         "These update on their own once fixed."),
        ("New papers to check", new_papers,
         "Add wrong matches to `exclude` in `data/papers-extra.yml`."),
    ]
    for (title, check, hint) in checks
        items = try
            check()
        catch err
            ["Check failed: $(sprint(showerror, err))"]
        end
        n += section(io, title, items, hint)
    end
    # The hand-written parts get a read-through every time, whatever the
    # automatic checks find.
    section(io, "Read through by hand", [
            "The home page intro and the research statement still describe my work",
            "The bio (`data/timeline.yml`) is up to date",
            "Current projects (`data/projects.yml`) are still current",
            "Groups (`data/orgs.yml`) and teaching (`data/teaching.yml`) are up to date",
            "Recent talks, reports and analyses are listed",
        ], "Tick each once checked.")
    open(file, "w") do f
        println(f, "Things on the site to check, from the quarterly check on $(today()).\n")
        if n == 0
            println(f, "The automatic checks found nothing this time.\n")
        end
        print(f, String(take!(io)))
        println(f, "To have an agent do this, comment `@seabbs-bot please update the site from this checklist` with any notes on what to keep.\n")
        println(f, "This was opened by a bot. Please ping @seabbs for any questions.")
    end
    println("wrote $(relpath(file, ROOT)) ($n items)")
    return 0
end

exit(main(ARGS))
