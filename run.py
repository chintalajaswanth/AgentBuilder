"""Run the agent from the command line, answering its questions as they come.

    python run.py "Data Analyst, Bangalore" --out samples/clear_run
    python run.py "Engineer, Texas" --out samples/ambiguous_run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scout.graph import build_graph
from scout.render import to_json, to_markdown
from scout.tools import reset_usage


def main() -> int:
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

    load_dotenv()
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
            answer = input("> ").strip()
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
        print(f"Wrote {out / 'brief.json'} and {out / 'brief.md'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
