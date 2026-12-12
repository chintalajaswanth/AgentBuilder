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

`GEMINI_MODEL` defaults to `gemini-2.5-flash`. The two `*_MIN_INTERVAL_SECONDS` settings space out calls so the free tiers are not tripped; leave them alone unless you are on a paid plan.

## Run

```bash
python run.py "Data Analyst, Bangalore" --out samples/clear_run
python run.py "Engineer, Texas" --out samples/ambiguous_run
```

If the request is ambiguous the agent prints its questions and waits for one line of input, then resumes from the same point. For an unattended run, pass the answers up front:

```bash
python run.py "Engineer, Texas" --answers "software engineering" "Austin" --out samples/ambiguous_run
```

Each run writes `brief.json` and `brief.md` into the `--out` directory. The two runs in `samples/` are produced by the two commands above.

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
| `write_brief` | Prose from the model, evidence and verdicts from Python |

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
- **Pay** uses postings that disclose salary. Adzuna also returns predicted salaries for postings that disclose nothing; those are counted separately, and only folded into the band when fewer than 10 postings disclose pay — which the brief then says. Hourly and monthly figures are annualised, and a figure outside a plausible annual range is dropped rather than averaged in.
- **Skills** are counted once per posting, with spelling variants merged through an alias table the model returns plus a small built-in table.
- **Confidence** is a threshold, not an opinion: High needs 30+ postings and 50%+ coverage of the relevant pool, Medium needs 10+ and 25%+, anything less is Low.
- **Outlook** is a threshold over demand-side signals only: under 15 relevant postings is Hard to fill, 60+ or a top-5 employer share of 40%+ is Competitive, and Favourable additionally needs at least 25% of postings to disclose pay.
- **Number guard**: any figure the model writes in the prose that the facts block does not support is flagged, the draft is retried once, and if it survives, the warning lands in run notes.

## Human in the loop

`ask_user` calls `interrupt()` with the questions. The graph stops, and `run.py` prints the payload and reads one line. It then calls `invoke(Command(resume=answer))` on the same `thread_id`, so the checkpointer replays the paused run with the answer added. `MemorySaver` is enough for a single process; the serializer is restricted to this project's own models.

An answer that says nothing ("idk", "not sure") is recorded as vague rather than treated as an answer, and the agent picks an interpretation instead of asking forever.

## Known limitations

- **No supply-side data.** The API says nothing about candidate availability, so "plenty of talent" is inferred from how crowded the market looks, not measured.
- **Pay coverage varies by market.** Indian postings in particular disclose salary rarely, so the band there is often built on predicted values or not available at all.
- **Relevance is a model judgement.** A posting that reads like the role but is not the role can still be counted.
- **Pay period is inferred from text.** The API's salary fields carry no period, so a posting that states neither hourly nor annual can be misread; implausible figures are dropped, not corrected.
- **Batching is sequential.** With the free tier's requests-per-minute ceiling, parallel batches would only queue, so the `Send` API is deliberately not used.
- **Location granularity is Adzuna's.** "Texas" and "Austin, TX" are not the same search, and the agent can only widen what the API resolves.
- **One process, one run.** State lives in memory, so a paused run does not survive restarting the process.

## Data and attribution

Job postings come from the [Adzuna API](https://developer.adzuna.com/). Market data and all analysis are my own; Adzuna provides the postings only. This project was built to evaluate the API's data for a technical assessment, which is what Adzuna's free developer key covers — commercial use needs a licence from them.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

21 tests cover the deterministic core — dedupe, percentiles, pay rules, skill merging, confidence and outlook thresholds, the number guard, plan repair, routing, and the pause and resume of `ask_user`. None of them need an API key.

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
tests/                  no-key tests for the core and the nodes
samples/                two runs: one clear request, one ambiguous
```
