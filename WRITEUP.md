# Talent Market Scout — write-up

## Architecture

The agent is one `StateGraph` of eight nodes over a single typed state:

`intake → (ask_user → intake)* → plan_search → fetch_postings → (broaden_search → fetch_postings)* → analyse_batches → merge_analysis → write_brief`

Two of those transitions are conditional edges, which is where the two decisions the brief asks for actually live in the graph rather than inside a node: `route_after_intake` (clarify or skip) and `route_after_fetch` (analyse, or broaden while rounds remain).

The design rule that shapes everything else: **the model labels, Python adds.** The model extracts per-posting facts (`relevant`, canonical skill spellings, pay period, stated currency) and writes prose. Every number in the brief — posting counts, median pay, the middle 50%, skill frequencies, confidence tags, the outlook rating — is computed in `scout/market.py` from posting ids. That is what makes a figure traceable, and it removes the most likely failure mode of this kind of agent: a fluent brief resting on an invented statistic. Each run also writes a `trace.json` next to the brief holding the plan, the posting ids, the per-batch findings and the merged analysis, so the traceability is checkable rather than claimed.

Two other choices I would defend:

- **A bounded tool loop inside `fetch_postings` rather than an open-ended agent.** The model decides which searches to run, but the loop is capped at four rounds and 250 postings, so API cost is bounded and the node's behaviour is predictable in a way a free-running agent loop is not.
- **Sequential batches, no `Send`.** Parallel batch analysis is the idiomatic LangGraph answer, but on a rate-limited free tier the batches would only queue behind each other. I traded a feature I could not use for simpler failure handling.

## Human-in-the-loop

`ask_user` calls `interrupt()` with 1-3 questions. The graph stops and the run's state persists under a `thread_id`; the caller resumes with `invoke(Command(resume=answer))` on the same thread, and the node picks up as if it had never stopped. A `MemorySaver` checkpointer backs this, with its serializer restricted to this project's own models.

Clarification is capped at two rounds inside `intake`, which also flips an unanswered case to "proceed and record the assumption". An answer that says nothing — "idk", "not sure" — is stored as vague rather than passed off as a real answer, and the brief says so.

## Failure modes

These came out of running it, not out of thinking about it.

- **The free tier ends runs.** Gemini allows roughly 20 model requests a day per model and a full run costs 8-10, so the second run of the day died on a 429 eleven calls in, with everything fetched and analysed and no brief. `write_brief` now catches that and assembles the prose from the computed facts in Python, with a run note saying that is what happened — the numbers survive, only the wording gets plainer. A rate limit that reports a retry delay longer than 90 seconds raises instead of being retried four times, which is what was quietly burning the quota.
- **Pay disclosure is worse than the API makes it look.** Of the first 50 Adzuna postings for "Data Analyst" in Bangalore, 4 carried a pay figure at all, and only 2 of the 27 relevant postings survived the plausibility checks — and Adzuna fills undisclosed salaries with its own predictions, so a naive band would have been a restatement of a guess. Texas was better at 21% disclosure. The band now names its own evidence count, says when it rests on predicted figures, and refuses to dress a single value up as a range.
- **My own alias table degraded correct output.** It mapped the canonical key `powerbi` to the variants, so a posting that spelled "Power BI" properly came out of the brief as "powerbi". The table now carries the industry spelling as the key and is consulted before the model's spellings.
- **Relevance is a model judgement, and it is strict.** "Engineer, Texas" came back with 63 postings and only 14 relevant ones, because "Engineer" alone matches several job families. That is the correct outcome for a vague request, but it means the demand number is a filter's output, not a market fact, so the brief reports fetched and relevant counts side by side.
- **Pay period is inferred from text.** The API's salary fields carry no period. A posting that states neither hourly nor annual can be misread, so implausible annualised figures are dropped rather than averaged in — and the drop count is reported.
- **No supply-side data exists.** "Plenty of talent relative to demand" cannot be measured, only inferred from how crowded the demand side looks. The outlook rating is therefore a demand heuristic wearing a supply-side label.
- **The thresholds are mine, not derived.** 30 postings for High, 15 for a thin market, 60 for crowded: defensible, but a different reviewer would pick different numbers, and the rating would move with them.
- **The number guard over-flags.** Prose that rounds aggressively ("roughly half") can trip it, so its output is a warning in run notes rather than a hard failure. In the sample runs it raised nothing, because the facts block now carries every figure in the form the brief quotes it.

## What I would build with more time

A second pause so the user approves or edits the search plan before fetching; parallel batch analysis via `Send` once the rate limit is not the binding constraint; a `Store` for cross-run preferences such as currency; a small web UI so the pause does not depend on a terminal; and an evaluation harness — a fixed set of role/location pairs with hand-checked expected ranges — so a prompt change can be measured rather than eyeballed.
