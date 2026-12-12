"""Brief to JSON and to Markdown a CSM can hand over."""

from __future__ import annotations

from .market import counted
from .schemas import MarketBrief


def to_json(brief: MarketBrief) -> str:
    return brief.model_dump_json(indent=2)


def to_markdown(brief: MarketBrief) -> str:
    notes = brief.run_notes
    lines = [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        f"_Generated {brief.generated_at}. {notes.postings_analysed} relevant postings analysed "
        f"out of {notes.postings_fetched} fetched._",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Insights",
        "",
    ]
    for insight in brief.insights:
        lines += [
            f"### {insight.area.capitalize()} — {insight.confidence} confidence "
            f"({counted(insight.postings_behind, 'posting')})",
            "",
            insight.statement,
            "",
            f"Evidence: {insight.evidence}.",
        ]
        if insight.caveat:
            lines.append(f"Caveat: {insight.caveat}")
        lines.append("")

    rec = brief.recommendations
    lines += [
        "## Recommendations",
        "",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {rec.salary_band}",
        f"- **Lead skills:** {', '.join(rec.lead_skills) if rec.lead_skills else 'none extracted'}",
        "",
        rec.rationale,
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason}",
        "",
        "## Run notes",
        "",
        f"- Postings fetched: {notes.postings_fetched}",
        f"- Postings analysed: {notes.postings_analysed}",
    ]
    if notes.questions_asked:
        lines.append("- Questions asked:")
        lines += [f"  - {q}" for q in notes.questions_asked]
        lines.append("- Answers given:")
        lines += [f"  - {a or '(no answer)'}" for a in notes.answers_given]
    else:
        lines.append("- No clarifying questions were needed.")
    if notes.assumptions:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in notes.assumptions]
    if notes.warnings:
        lines.append("- Warnings:")
        lines += [f"  - {w}" for w in notes.warnings]

    return "\n".join(lines) + "\n"
