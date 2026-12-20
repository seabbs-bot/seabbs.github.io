# Brief: EpiNow2 in Wren

Working brief for agents and reviewers on this post.
Not rendered (leading underscore). Drop before merge if not wanted in the repo.

## Sam's prompt (verbatim, 2026-12-20)

> Right I want to write a blgo post about recreating the EpiNow2 default model using Wren in Julia. I want to use my language style and structure and llm review commets i gave on my recent CR blog post. I want to use CR.jl to power the model recreation. I want the artcile to run EPino2 as a baseline i.e with cmdstanr using the github main discuss runtime run it on non tribla amounts of time ine 120 days. Then I want to write a version in Wren Both models should have ascertaintment day of the week etc the wren model uses CR as heavily as possible lilely the dev branch as it has new features. We want to sow the wren model on CPU furst in nuts then GPU. Then using the power of CR and wren submodels and composabilityu (so this feeds into how we first write the model we want to extend the EpiNow2 model to include multiple locatins with mixing between locations? Again show CPUI and GPU. we want writing style afrom me but also ideas and approahces inthe juliabayes docs as they are a nice style. We use the macv CPU and GPU I think? We want to start with a little potted history of EpiNow2 essentially I started work in real time modelling of infectious idsease outbreaks on the 3rd of Jan 2020. Pivotting to working on ncovthen blah EpiNOw werong oh dear Gostic. Monk cave hermit epinow2 like model. Developed for a year of so without support. Then burn out lack of dev. EPuiNow2 included into the EPiverse so otehrs worked on it but I moved away due to lack of funding. COntinue toi support and add new features adding more when contracting wit hte US CDC as they used it int their weekly Rt estimates nad other modelling task. Continued to support as the Epiverse ended and those working on it moved on. LLMS have allowed us to increase performacne substantially espicially through custom adjoints and searech ing fro more efficient parametersaitosn. Good rtest case orfLLM driven dev between Sb and I as both heavily using LLms to try and make up for lack of reseaouces and time. I have a blog post on this recent talks etc its consie short clear etc dropdowns for some things if to much. Save this priompt somwewhere for inspo and erf back get agents to work on componetns and tasks you set and steer gbet reviewers to review based on your giduaicen. Push to a PR. We want this pre rendered right but repro as our recent blog was. Note sure that GPS are GPU friendly in Wren at the moment so perhaps we use drandom walk with edpepeltion version fo epinow2 with delays uncertain and ascertainment and right truncation. Use i.e censoreddisitubtiosn dev vbranch as nweeded. Need to end on tthe potenial promiose of Wreen GPU accerlated modls real time fitting in JUlia on GPU for i.e stamning in a day of data at a time much more complex models lower compute cost easy to scale and deploy in lower researcoure cwettings benefit of PPL and a composable domain speciifci framework is that easy for users readers to understand lower token cost for lLM s to write ome way of encaputualed and checking expert domain knowledge. Not clear what level of abxtaaction is correct fror domain tools these days. PPL level is qutie a lock in risk compsoabelturingidmodels example locked into Turing. CR liklely overly low level so need to experiment with other levels of abstrraction epiaware.org a place where doing that as well as trialling heavily agentic workflows to try and make up for lack of resources due to lack of funding/focus on preparing the tools we will needf inthe future.

### Follow-ups in the same session

- Style model: https://juliabayes.org/previews/PR123/news/posts/2026-12-20-sufficient-statistics-for-fun-and-plausible-deniability/ ("a lovely blog post").
- Also draw on the Wren announcement post: https://juliabayes.org/news/posts/2026-12-01-announcing-wren/
- JuliaBayes posts have nice code highlighting. Consider doing the same.
- Write the model as a set of Wren submodels.
- Make it very efficient. Say where we do that and link out in dropdowns (Wren and JuliaBayes docs) for readers who want more.
- Style guidance is the steer Sam gave in git history on the CR post (`posts/2026-12-08-composable-recurrences`).
- Use the Wren model to simulate prior predictive draws. Make the point that one model does prior simulation, fitting and prediction, unlike Stan (true of other Julia PPLs too).
- All delays uncertain in both models.
- Note that Julia's delay estimation tools are not yet as good as R's (epidist, epidisttree), and that Sam is building them up in EpiAware.
- Why rewrite in Julia: EpiNow2 is widely used by public health agencies in outbreak response but hard to customise. Julia trim lets us compile to C++ and wrap it as a custom package (https://bsky.app/profile/seabbs.bsky.social/post/3n4xkawxsmk2l). Whitty's 80% is a moving target. People use it to mean what they have done or can offer, when we could do much better. Hard-to-customise tools lead to ad hoc modelling, which commonly has mistakes, so biased inference and perhaps wrong decisions. Be kind. Example: the Science BDBV paper imputes missing onsets with a backwards sample (https://bsky.app/profile/seabbs.bsky.social/post/3n27max5wnk2v). Composable tools may let us do better (epiaware.org, the composable models paper).
- Cite the workflow paper where submodels come in, as they let us follow the workflow.

## Style rules (from the CR post history and Sam's CLAUDE.md)

Distilled from the commit history of the ComposableRecurrences post (`git log -- posts/2026-12-08-composable-recurrences`), Sam's own edits in `1b8a9bb`, and the writing rules in his CLAUDE.md.

- First person, Sam's own sentences. Keep close to his phrasing in this brief. "I hope that" over "We think".
- Flowing paragraphs, not bullet lists. One sentence per line in the source.
- Short sentences. Cut trailing clauses. Split rather than chain with commas, semicolons or dashes.
- Open sections with the point or the worry, not with setup.
- Show, don't tell. Lead into code and figures plainly.
- Link generously: PRs, issues, docs pages, earlier posts and talks. Cite tools and methods in `references.bib` with checked DOIs.
- Put boring details (hardware, versions, threads, caveats) in `<details>` dropdowns. Fold long code (plotting, data prep) in dropdowns. Keep model code visible.
- Maths in an aligned block that matches the code symbol for symbol, with a short paragraph defining each symbol.
- Honest about what the robots did and where it might be wrong. Light self-deprecating asides are fine (e.g. "so very old and rubbish", "Please, sir or madam, may I have some more GPU?"). Do not overdo it.
- Benchmarks: say exactly what is timed, what is excluded (compilation, setup), the machine and the versions. Light and dark SVG figures with `.light-content`/`.dark-content`.
- Reproducible: a `bench/` folder with a pinned Julia environment (and an R lockfile or session info), scripts, CSV outputs and a short README with commands. The post is pre-rendered from saved outputs. It does not run code at render time.
- No LLM words (comprehensive, leverage, robust, novel, landscape, harness, streamline, etc). Minimal colons. UK English.
- End warm and open: what I don't know, invite feedback, the funding ask in a light tone.

## Ideas to borrow from the JuliaBayes posts

- One running example built up step by step. Each step is a short code block, its printed output, then a sentence on what the numbers mean.
- Short code blocks (3 to 15 lines). Maths only where the argument needs it.
- Separate measured from projected numbers. Say what the timing excludes.
- Wren specifics to use: `@wren`, submodels via `prefix ~ submodel()` returning what the parent needs, `@iid`, `@observe`, `@bmodel model DEFAULT_AD` for lp and gradient timings, `nuts(model, niters, nchains; adtype=...)`, `AutoReactant(DEFAULT_AD)` for Reactant, `summarystats` on the FlexiChain.
- Code highlighting in the JuliaBayes style (see their site CSS/theme).

## Plan

1. **History.** A short potted history of EpiNow2 from 3 January 2020 to now (outline in Sam's prompt). Link the earlier posts (`2022-03-25-rt-reflections`, `2023-01-04-iisa-data-models-and-modellers-during-a-global-pandemic`), the Gostic et al. paper, the EpiNow2 papers, the CDC Rt work and the EpiNow2 adjoint PR. Sam to fill gaps.
2. **Baseline.** EpiNow2 from GitHub main via cmdstanr. 120 days of data. Random walk Rt (no GP), uncertain generation time, incubation and reporting delays, day-of-week effect, ascertainment, right truncation, negative binomial reports. Record runtime, ESS per second, settings and session info.
3. **Wren on CPU.** The same model as Wren submodels built on ComposableRecurrences (dev or latest main) and CensoredDistributions for the delays. Check it against EpiNow2 (same data, same priors, posterior comparison). NUTS on CPU with Enzyme.
4. **Wren on GPU.** Same model with `AutoReactant`. Reactant does not support Apple GPUs, so GPU runs go on the CUDA box. Mac CPU via Reactant as well.
5. **Many locations.** Compose the submodels into a multi-location model with mixing (and depletion). CPU and GPU, scaling with locations.
6. **Close.** The promise: real-time fitting on GPU one day of data at a time, more complex models at lower cost, easy to deploy in lower-resource settings. Why a PPL plus a composable domain-specific layer helps readers, users and LLMs (lower token cost, a way to encode and check expert knowledge). Open question on the right level of abstraction. PPL-level lock-in (ComposableTuringIDModels and Turing). CR probably too low level. epiaware.org as the place to try other levels and agent-heavy workflows. The funding situation.
