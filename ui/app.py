"""Streamlit dashboard for the Talent Market Scout Agent.

Two ways to use it:

1. **Sample runs** -- browse the two committed runs in ``samples/`` as a
   readable dashboard.
2. **Live run** -- type a hiring request and run the graph end to end.

Run it with::

    .venv/Scripts/python -m streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
sys.path.insert(0, str(ROOT))

# Make a local .env available to the whole app, not just the live run.
load_dotenv(ROOT / ".env")


st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


def _load_secrets() -> None:
    """Bridge hosted secrets into environment variables, lazily.

    The core agent reads ``os.getenv(...)`` (see scout/llm.py and scout/tools.py).
    Locally that comes from ``.env``; on Streamlit Community Cloud there is no
    ``.env``, so copy string secrets from ``st.secrets`` into the environment.
    This is only called on a live run, and it skips the lookup when no secret
    source exists, so Streamlit does not print a "No secrets found" banner.
    """
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return
    try:
        paths = st.config.get_option("secrets.files") or []
    except Exception:
        paths = []
    has_source = any(
        (str(path).endswith(".toml") and os.path.isfile(path)) or os.path.isdir(path)
        for path in paths
    )
    if not has_source:
        return
    try:
        secrets = dict(st.secrets)
    except Exception:
        return
    for key, value in secrets.items():
        if isinstance(value, str) and not os.getenv(key):
            os.environ[key] = value

CONFIDENCE_COLOUR = {"High": "green", "Medium": "orange", "Low": "red"}


# --- loading ---------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_run(folder: str) -> tuple[dict, dict | None]:
    path = SAMPLES / folder
    brief = json.loads((path / "brief.json").read_text(encoding="utf-8"))
    trace_path = path / "trace.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
    return brief, trace


def list_runs() -> list[str]:
    if not SAMPLES.exists():
        return []
    return sorted(p.name for p in SAMPLES.iterdir() if (p / "brief.json").exists())


# --- rendering -------------------------------------------------------------


def render_brief(brief: dict, trace: dict | None) -> None:
    analysis = (trace or {}).get("analysis", {})
    demand = analysis.get("demand", {})
    pay = analysis.get("pay", {})
    notes = brief["run_notes"]

    st.markdown(f"## {brief['role']} — {brief['location']}")
    st.caption(f"Generated {brief['generated_at']}")

    cols = st.columns(4)
    cols[0].metric("Postings fetched", notes["postings_fetched"])
    cols[1].metric("Relevant", notes["postings_analysed"])
    if demand.get("top5_share") is not None:
        cols[2].metric("Top-5 employer share", f"{demand['top5_share']:.0%}")
    if pay.get("disclosure_share") is not None:
        cols[3].metric("Pay disclosure", f"{pay['disclosure_share']:.0%}")

    st.markdown("### Summary")
    st.write(brief["summary"])

    st.markdown("### Insights")
    for insight in brief["insights"]:
        colour = CONFIDENCE_COLOUR.get(insight["confidence"], "gray")
        st.markdown(
            f"**{insight['area'].capitalize()}** · "
            f":{colour}[{insight['confidence']} confidence] · "
            f"{insight['postings_behind']} postings"
        )
        st.write(insight["statement"])
        caption = f"Evidence: {insight['evidence']}"
        if insight.get("caveat"):
            caption += f" — {insight['caveat']}"
        st.caption(caption)

    rec = brief["recommendations"]
    st.markdown("### Recommendations")
    st.markdown(
        f"- **Job title:** {rec['job_title']}\n"
        f"- **Salary band:** {rec['salary_band']}\n"
        f"- **Lead skills:** {', '.join(rec['lead_skills']) or 'none extracted'}"
    )
    st.write(rec["rationale"])

    outlook = brief["hiring_outlook"]
    st.markdown(f"### Hiring outlook: **{outlook['rating']}**")
    st.write(outlook["reason"])

    st.markdown("### Run notes")
    if notes["questions_asked"]:
        st.markdown("**Questions asked:**")
        for question in notes["questions_asked"]:
            st.markdown(f"- {question}")
        st.markdown("**Answers given:**")
        for answer in notes["answers_given"]:
            st.markdown(f"- {answer or '(no answer)'}")
    else:
        st.caption("No clarifying questions were needed.")
    if notes.get("assumptions"):
        st.markdown("**Assumptions:**")
        for item in notes["assumptions"]:
            st.markdown(f"- {item}")
    if notes.get("warnings"):
        st.warning("\n".join(notes["warnings"]))

    if trace:
        with st.expander("Trace — the audit trail behind every number"):
            st.json(
                {
                    "raw_request": trace.get("raw_request"),
                    "plan": trace.get("plan"),
                    "postings_fetched": len(trace.get("postings", [])),
                    "analysis": trace.get("analysis"),
                }
            )


def sample_tab() -> None:
    runs = list_runs()
    if not runs:
        st.info("No sample runs found under samples/.")
        return
    folder = st.selectbox("Sample run", runs)
    brief, trace = load_run(folder)
    render_brief(brief, trace)


def how_it_works_tab() -> None:
    st.markdown(
        """
### The graph

```
intake ─┬─(clear)──────────────► plan_search ─► fetch_postings ─┬─(enough)─► analyse_batches
        └─(ambiguous)─► ask_user ─► intake                      └─(too few)─► broaden_search ─► fetch_postings
                                                                        │
                          analyse_batches ─► merge_analysis ─► write_brief ─► END
```

### What each node does

| Node | What it does |
| --- | --- |
| `intake` | Reads the request into a typed `HiringRequest`, decides if it is clear |
| `ask_user` | The human-in-the-loop pause: `interrupt()` with 1-3 questions |
| `plan_search` | Drafts title variants, location, country, currency, window, target |
| `fetch_postings` | Tool-calling loop over the Adzuna tool, deduplicating as it goes |
| `broaden_search` | Widens titles, location and date window; at most twice |
| `analyse_batches` | One structured extraction call per batch of 40 postings |
| `merge_analysis` | Pure Python: demand, pay and skill numbers |
| `write_brief` | Prose from the model, evidence and verdicts from Python |

### The design rule

**The model labels, Python adds.** Every number in the brief is computed in
`scout/market.py` from posting ids, so each figure traces back to real postings.
"""
    )


# --- live run --------------------------------------------------------------


def _new_run(request: str, thread: str):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    _load_secrets()
    from scout.graph import build_graph

    app = build_graph()
    config = {"configurable": {"thread_id": thread}}
    result = app.invoke({"raw_request": request}, config)
    return app, config, result


def _friendly_error(exc: Exception) -> str | None:
    """Turn a missing-key failure into a clear, non-scary notice."""
    message = str(exc)
    needles = (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "API key",
        "api key",
    )
    if any(needle in message for needle in needles):
        return (
            "Live run needs API keys. Add them to `.env` locally (see the "
            "README) or to this app's Secrets, then try again."
        )
    return None


def live_tab() -> None:
    st.caption("Run a fresh hiring request end to end.")

    if "live" not in st.session_state:
        st.session_state.live = None

    state = st.session_state.live

    request = st.text_input(
        "Hiring request", value="Data Analyst, Bangalore", key="live_request"
    )
    if st.button("Run agent", type="primary") and request.strip():
        with st.spinner("Running the graph… this can take a few minutes."):
            try:
                app, config, result = _new_run(request, "ui-run")
                st.session_state.live = {"app": app, "config": config, "result": result}
            except Exception as exc:  # noqa: BLE001 - surface any failure to the user
                hint = _friendly_error(exc)
                if hint:
                    st.info(hint)
                else:
                    st.error(f"Run failed: {exc}")
                st.session_state.live = None
        state = st.session_state.live

    if not state:
        return

    result = state["result"]
    if "__interrupt__" in result:
        questions = result["__interrupt__"][0].value.get("questions", [])
        st.markdown("### The agent needs a few details")
        for question in questions:
            st.markdown(f"- {question}")
        answer = st.text_input("Your answer", key="live_answer")
        if st.button("Send answer") and answer.strip():
            from langgraph.types import Command

            with st.spinner("Resuming after the pause…"):
                try:
                    resumed = state["app"].invoke(
                        Command(resume=answer), state["config"]
                    )
                    st.session_state.live = {
                        **state,
                        "result": resumed,
                    }
                except Exception as exc:  # noqa: BLE001
                    hint = _friendly_error(exc)
                    if hint:
                        st.info(hint)
                    else:
                        st.error(f"Resume failed: {exc}")
            st.rerun()
        return

    brief = result.get("brief")
    if brief is None:
        st.warning("The run ended without a brief.")
        return
    render_brief(brief.model_dump(mode="json"), None)


# --- layout ----------------------------------------------------------------


st.title("🔎 Talent Market Scout")
st.caption(
    "A human-in-the-loop LangGraph agent that turns a hiring request into an "
    "evidence-backed talent market brief."
)

tab_samples, tab_live, tab_how = st.tabs(["Sample runs", "Live run", "How it works"])
with tab_samples:
    sample_tab()
with tab_live:
    live_tab()
with tab_how:
    how_it_works_tab()
