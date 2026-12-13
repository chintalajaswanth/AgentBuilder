# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role will be to hire.

The agent pauses to ask for what it needs, gathers real postings from the Adzuna jobs API, analyses them in batches, and writes a structured brief as JSON and Markdown.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install -r requirements.txt
cp .env.example .env            # then fill it in
```

`.env` needs two keys:

| Variable | Where it comes from |
| --- | --- |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free key at developer.adzuna.com |
| `GOOGLE_API_KEY` | Free key at aistudio.google.com |

`GEMINI_MODEL` defaults to `gemini-3.5-flash`. On the free tier one model serves about 20
requests a day and one run costs 8-10 of them, so a day is roughly two runs; the two
`*_MIN_INTERVAL_SECONDS` settings space out calls so the limits are not tripped mid-run. Leave
them alone unless you are on a paid plan.

## Run

```bash
python run.py "Data Analyst, Bangalore" --out samples/clear_run
python run.py "Engineer, Texas" --out samples/ambiguous_run
```

If the request is ambiguous the agent prints its questions and waits for one line of input, then
resumes from the same point. For an unattended run, pass the answers up front:

```bash
python run.py "Engineer, Texas" \
  --answers "Mid-level, about 3-5 years, backend-leaning. Austin, would also look at Dallas." \
  --out samples/ambiguous_run
```

Each run writes three files into the `--out` directory:

- `brief.json` / `brief.md` — the brief itself
- `trace.json` — the parsed request, the search plan, every posting id fetched (without the
  description text), the per-batch findings and the computed analysis, so any number in the brief
  can be checked against the postings it came from

The two runs in `samples/` are produced by the two commands above.

## Optional web UI

A small Streamlit dashboard renders the two sample runs (no API calls, no credits)
and can also run a fresh request live, including the clarifying pause.

```bash
pip install -r requirements.txt
python -m streamlit run ui/app.py
```

Then open http://localhost:8501. Browsing the sample runs costs nothing; the
"Live run" tab drives the same graph and therefore the same APIs.

### Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub (it is public).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. **New app** → repository `chintalajaswanth/AgentBuilder`, branch `main`,
   main file path `ui/app.py`.
4. **Advanced settings → Secrets**, either leave it empty (the sample tabs work
   with no keys) or paste your keys to enable the live tab:

   ```toml
   GOOGLE_API_KEY = "..."
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GEMINI_MODEL = "gemini-3.5-flash"
   ```

   Add `ENABLE_LIVE = "0"` to keep the public app read-only (sample tabs only)
   so visitors cannot spend your API quota.
5. Deploy. The app gets a public `*.streamlit.app` URL on the free tier.

## The graph

```
intake ─┬─ clear ─────────────────────────► plan_search ─► fetch_postings ─┬─ enough ──► analyse_batches
        └─ ambiguous ─► ask_user ─► intake                                   └─ too few ─► broaden_search ─► fetch_postings
                                                                                    │
                              analyse_batches ─► merge_analysis ─► write_brief ─► END
```

| Node | What it does |
| --- | --- |
| `intake` | Reads the request into a typed `HiringRequest` and decides whether it is clear enough to search |
| `ask_user` | The pause: `interrupt()` with 1-3 questions, resumed with `Command(resume=...)` |
| `plan_search` | Drafts title variants, location, country, currency, window and target |
| `fetch_postings` | Model-with-tools loop over the Adzuna tool, deduplicating as it goes |
| `broaden_search` | Widens titles, location and date window; at most twice |
| `analyse_batches` | One structured extraction call per batch of 40 postings |
| `merge_analysis` | Pure Python: demand, pay and skill numbers |
| `write_brief` | Prose from the model, evidence and verdicts from Python; if the model cannot be reached, Python writes plain prose from the same facts |

Two routing decisions are conditional edges in the graph: `route_after_intake` (clarify or skip) and `route_after_fetch` (analyse or broaden). Clarification is capped at two rounds inside `intake`, so the ask loop cannot spin.

## State

`MarketScoutState` in `scout/state.py` is a `TypedDict`. Nodes return partial dicts and LangGraph overwrites, so no field needs a reducer.

| Field | Why it exists |
| --- | --- |
| `raw_request` | What the user typed, never rewritten, so run notes can quote it |
| `request` | The request as the model understood it, refined after each answer |
| `clarity` | The last clarity judgement: clear or not, the questions, the reason |
| `clarify_rounds` | How many times the agent has already asked |
| `qa_log` | Every question and answer, in order, for run notes |
| `assumptions` | What the agent assumed when it proceeded despite ambiguity |
| `plan` | The current search plan, rewritten by each broaden round |
| `broaden_count` | How many times the search has been widened |
| `postings` | Deduplicated postings gathered so far |
| `batch_findings` | Per-batch extractions, before any merging |
| `analysis` | The computed demand, pay and skill numbers |
| `brief` | The finished brief |
| `warnings` | Anything a reader should know before trusting the brief |

## Where the numbers come from

The model labels and extracts. Python does every addition. A figure in the brief can therefore be traced back to a set of posting ids, and no number in the brief is generated.

- **Demand** counts only postings the model marked relevant, and reports how many were fetched alongside.
- **Pay** uses postings that disclose salary. Adzuna also returns predicted salaries for postings that disclose nothing; those are counted separately, and only folded into the band when fewer than 10 postings disclose pay — which the band then says, figure and all. Hourly and monthly figures are annualised, and a figure outside a plausible annual range is dropped rather than averaged in. When every usable figure lands on one value the band says "a single usable pay figure" instead of printing it as a range.
- **Skills** are counted once per posting. Spelling variants merge through an alias table the model returns plus a small built-in one; the built-in table carries the industry spelling ("Power BI", "PostgreSQL") and wins, so a lower-case variant in a posting cannot degrade the brief.
- **Confidence** is a threshold, not an opinion: High needs 30+ postings and 50%+ coverage, Medium needs 10+ and 25%+, anything less is Low. Coverage means the relevant denominator for that area — fetched-to-relevant for demand, disclosure share for pay, extraction share for skills. Two insights on the same area get numbered labels so no two headings collide.
- **Outlook** is a threshold over demand-side signals only: under 15 relevant postings is Hard to fill, 60+ or a top-5 employer share of 40%+ is Competitive, and Favourable additionally needs at least 25% of postings to disclose pay.
- **Number guard**: any figure the model writes in the prose that the facts block does not support is flagged, the draft is retried once, and if it survives, the warning lands in run notes.

## Human in the loop

`ask_user` calls `interrupt()` with the questions. The graph stops, and `run.py` prints the payload and reads one line. It then calls `invoke(Command(resume=answer))` on the same `thread_id`, so the checkpointer replays the paused run with the answer added. `MemorySaver` is enough for a single process; the serializer is restricted to this project's own models.

An answer that says nothing ("idk", "not sure") is recorded as vague rather than treated as an answer, and the agent picks an interpretation instead of asking forever. `intake` also drops any question it already asked, so a second round only ever contains something new — if the model asks the same thing twice, the agent proceeds and records the assumption instead of spending the round.

## Known limitations

Measured on live runs rather than guessed, which is why some of them name a number:

- **No supply-side data.** The API says nothing about candidate availability, so "plenty of talent" is inferred from how crowded the market looks, not measured.
- **Pay disclosure is poor, and it is worse in some markets than others.** In a Bangalore "Data Analyst" run, 4 of the first 50 postings carried any pay figure and only 2 of the 27 relevant ones were usable, so the band was Adzuna's prediction, not the market's price. A Texas run was better at 21%. Where the evidence is that thin the brief says so rather than quoting a confident range.
- **Relevance is a model judgement.** A posting that reads like the role but is not the role can still be counted — and the reverse: only 14 of 63 postings came back relevant for "Engineer, Texas" even after the role was narrowed, because the title alone matches several jobs.
- **Pay period is inferred from text.** The API's salary fields carry no period, so a posting that states neither hourly nor annual can be misread; implausible figures are dropped, not corrected.
- **The free tier bounds a run more than the code does.** Roughly 20 model requests a day per model against 8-10 per run, so two runs is a day. Batching is sequential for the same reason: with a requests-per-minute ceiling, parallel batches would only queue, so the `Send` API is deliberately not used. If the model is unreachable when the brief is being written, the run keeps its computed numbers and writes the prose in Python, and says that is what happened.
- **Location granularity is Adzuna's.** "Texas" and "Austin, TX" are not the same search, and the agent can only widen what the API resolves.
- **One process, one run.** State lives in memory, so a paused run does not survive restarting the process.

## Data and attribution

Job postings come from the [Adzuna API](https://developer.adzuna.com/). Market data and all analysis are my own; Adzuna provides the postings only. This project was built to evaluate the API's data for a technical assessment, which is what Adzuna's free developer key covers — commercial use needs a licence from them.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

28 tests cover the deterministic core — dedupe, percentiles, pay rules, skill merging, confidence
and outlook thresholds, the number guard, plan repair, routing, the pause and resume of `ask_user`,
the band's wording when pay is thin or single-valued, and the fallback brief written when the model
cannot be reached. None of them need an API key.

## Layout

```
run.py                  CLI: runs the graph, answers the pause, writes the brief
scout/state.py          the state schema
scout/schemas.py        model-filled drafts and computed results
scout/market.py         every number in the brief
scout/tools.py          Adzuna as a LangChain tool
scout/llm.py            throttled model client, backoff, structured output
scout/prompts.py        the prompts
scout/nodes.py          the nodes and the routing functions
scout/graph.py          the StateGraph and checkpointer
scout/render.py         JSON and Markdown output
ui/app.py               optional Streamlit dashboard (sample runs + live run)
tests/                  no-key tests for the core and the nodes
samples/                two runs: one clear request, one ambiguous, each with a trace.json
```
