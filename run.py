"""Run the agent from the command line, answering its questions as they come.

    python run.py "Data Analyst, Bangalore" --out samples/clear_run
    python run.py "Engineer, Texas" --out samples/ambiguous_run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scout.graph import build_graph
from scout.render import to_json, to_markdown
from scout.tools import reset_usage

load_dotenv(Path(__file__).with_name(".env"))


def _write_trace(result: dict, out: Path) -> None:
    """Everything between the raw request and the numbers, so a reader can re-check them."""
    trace = {
        "raw_request": result.get("raw_request", ""),
        "request": _dump(result.get("request")),
        "clarify_rounds": result.get("clarify_rounds", 0),
        "qa_log": result.get("qa_log", []),
        "assumptions": result.get("assumptions", []),
        "plan": _dump(result.get("plan")),
        "postings": [
            {k: v for k, v in p.items() if k != "description"}
            for p in result.get("postings", [])
        ],
        "batch_findings": [_dump(b) for b in result.get("batch_findings", [])],
        "analysis": _dump(result.get("analysis")),
        "warnings": result.get("warnings", []),
    }
    (out / "trace.json").write_text(
        json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _dump(model) -> dict | None:
    return model.model_dump(mode="json") if model is not None else None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--thread-id", default="run-1", help="checkpoint thread for this run")
    parser.add_argument("--out", default=None, help="directory to write brief.json and brief.md into")
    parser.add_argument(
        "--answers",
        nargs="*",
        default=None,
        help="answers to the clarifying questions, in order, for an unattended run",
    )
    args = parser.parse_args()

    reset_usage()

    app = build_graph()
    config = {"configurable": {"thread_id": args.thread_id}}
    queued = list(args.answers or [])
    result = app.invoke({"raw_request": args.request}, config)

    while "__interrupt__" in result:
        questions = result["__interrupt__"][0].value.get("questions", [])
        print("\nThe agent needs a few details before it can search:")
        for question in questions:
            print(f"  - {question}")
        if queued:
            answer = queued.pop(0)
            print(f"> {answer}")
        else:
            try:
                answer = input("> ").strip()
            except EOFError:
                print("(no stdin available, so treating this as unanswered)")
                answer = ""
        result = app.invoke(Command(resume=answer), config)

    brief = result.get("brief")
    if brief is None:
        print("The run ended without a brief.", file=sys.stderr)
        return 1

    markdown = to_markdown(brief)
    print("\n" + markdown)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(to_json(brief), encoding="utf-8")
        (out / "brief.md").write_text(markdown, encoding="utf-8")
        _write_trace(result, out)
        print(f"Wrote {out / 'brief.json'}, {out / 'brief.md'} and {out / 'trace.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
