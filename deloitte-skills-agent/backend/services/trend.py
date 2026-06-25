"""LLM market-knowledge trend verdict (Agent 3, independent of the statistical one).

The reasoning perspective depends on the scope:
  - Company sheets  -> judged for THAT specific company; the note is company-specific.
  - Combined sheet  -> judged at the overall INDUSTRY / market level; the note is
                       industry-wide (not about any single company).

This is deliberately separate from the slope-based statistical verdict so the two can be
compared side by side.
"""
from __future__ import annotations

from agents.llm import json_chat
from config import get_settings

_s = get_settings()

COMPANY_SYSTEM = """You are a labor-market analyst. For each SKILL, decide whether demand is
Emerging, Stable, or Declining for the SPECIFIC company named below, within the given function.
Use your knowledge of that company — its industry, products, strategy and technology direction.
The "note" MUST be specific to that company's situation, not generic market commentary. Be decisive.
Respond with JSON only:
{ "skills": [ { "skill": "<exact skill>", "category": "Emerging|Stable|Declining", "note": "<=14 word company-specific reason" } ] }"""

INDUSTRY_SYSTEM = """You are a labor-market analyst. For each SKILL, decide the INDUSTRY-WIDE
demand trend (overall market, aggregated across ALL employers) for the given function —
Emerging, Stable, or Declining. Use broad market knowledge: technology adoption/obsolescence and
sector-wide hiring trends. The "note" MUST be an industry-level rationale, NOT about any single
company. Be decisive.
Respond with JSON only:
{ "skills": [ { "skill": "<exact skill>", "category": "Emerging|Stable|Declining", "note": "<=14 word industry-level reason" } ] }"""

_VALID = {"emerging", "stable", "declining"}
_INDUSTRY_LABELS = {"combined", "(combined)", "the overall market", "overall", ""}


def llm_categories(company: str, function: str, skills: list[str]) -> dict[str, dict]:
    """Return {skill_lower: {"category","note"}} for the given scope.

    If `company` is the Combined/industry scope, reasoning is industry-wide; otherwise it
    is specific to that company.
    """
    result: dict[str, dict] = {}
    if not skills or not _s.TREND_LLM_ENABLED:
        return result

    is_industry = str(company or "").strip().lower() in _INDUSTRY_LABELS
    system = INDUSTRY_SYSTEM if is_industry else COMPANY_SYSTEM

    batch = _s.NAMING_BATCH
    for i in range(0, len(skills), batch):
        chunk = skills[i:i + batch]
        if is_industry:
            header = (f"Function: {function}\n"
                      f"Perspective: overall INDUSTRY / market, across all employers.")
        else:
            header = (f"Company: {company}\nFunction: {function}\n"
                      f"Perspective: this company specifically.")
        user = header + "\nSkills:\n" + "\n".join(f"- {s}" for s in chunk)
        try:
            data = json_chat(system, user)
            for item in data.get("skills", []):
                sk = str(item.get("skill", "")).strip()
                cat = str(item.get("category", "")).strip().capitalize()
                if sk and cat.lower() in _VALID:
                    result[sk.lower()] = {"category": cat,
                                          "note": str(item.get("note", "")).strip()}
        except Exception:
            pass
    return result
