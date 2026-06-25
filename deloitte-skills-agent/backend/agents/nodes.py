"""The three agents, implemented as LangGraph nodes.

Agent 1  - Function Alignment   : does this JD belong to a known function?
Agent 2  - Skill Extraction     : pull the skills out of the JD.
Agent 3  - Skill Standardization: normalise those skills to canonical names.

Each node receives the shared JDState and returns a partial update.
"""
from __future__ import annotations

from langgraph.graph import END

from config import get_settings
from .llm import json_chat
from .state import JDState

_settings = get_settings()


def _jd_text(record: dict) -> str:
    title = str(record.get("JobTitle", "") or "")
    desc = str(record.get("JobDescription", "") or "")
    text = f"Job Title: {title}\n\nJob Description:\n{desc}"
    return text[: _settings.MAX_JD_CHARS]


# --------------------------------------------------------------------------
# Agent 1 — Function Alignment
# --------------------------------------------------------------------------
ALIGN_SYSTEM = """You are a workforce-taxonomy analyst at a consulting firm.
You are given a list of business FUNCTIONS (each with a name and definition)
and a single JOB POSTING (title + description).

Decide whether the job posting clearly belongs to ONE of the listed functions.
- Match on the actual work described, not just keywords.
- If it fits one function, return that function's exact name.
- If it does not clearly fit any function, it must be skipped.

Respond with JSON only:
{
  "aligned": true | false,
  "function_name": "<exact function name from the list, or null>",
  "reason": "<one short sentence>"
}"""


def agent1_align(state: JDState) -> dict:
    functions = state["functions"]
    func_block = "\n".join(
        f"- {f['name']}: {f.get('definition', '').strip()}" for f in functions
    )
    user = (
        f"FUNCTIONS:\n{func_block}\n\n"
        f"JOB POSTING:\n{_jd_text(state['record'])}"
    )
    data = json_chat(ALIGN_SYSTEM, user)

    aligned = bool(data.get("aligned"))
    matched = data.get("function_name")
    # Guard: only accept a function name that actually exists in the list.
    valid_names = {f["name"] for f in functions}
    if matched not in valid_names:
        matched, aligned = None, False

    return {
        "aligned": aligned,
        "matched_function": matched,
        "alignment_reason": str(data.get("reason", "")),
    }


def route_after_alignment(state: JDState) -> str:
    """Conditional edge: continue to extraction only if aligned."""
    return "extract" if state.get("aligned") else "skip"


# --------------------------------------------------------------------------
# Agent 2 — Skill Extraction
# --------------------------------------------------------------------------
EXTRACT_SYSTEM = """You are an expert skills analyst. From a single job posting, extract
the FUNCTIONAL and TECHNICAL skills genuinely required to perform the role. Use the given
business function as context. Be thorough and decisive: a detailed posting usually contains
roughly 8-18 distinct skills — extract all of them, do not under-extract, and do not pad.

INCLUDE (these ARE skills):
- Technical skills: tools, technologies, platforms, programming languages, analytical
  techniques (e.g. "SQL", "Power BI", "Python", "ETL", "Machine Learning",
  "Statistical Analysis", "Data Visualization").
- Functional / domain competencies: the actual capabilities the work requires
  (e.g. "Credit Risk Assessment", "Financial Modeling", "Campaign Management",
  "Demand Forecasting", "Process Optimization", "Stakeholder Management").
- Core skills that are clearly standard for this role + function but not spelled out
  word-for-word may be inferred — stay grounded; never invent specific named products.

DO NOT INCLUDE (never output these):
- Academic fields / degree majors on their own ("Computer Science", "Statistics",
  "Business", "Engineering").
- Language proficiency or test names ("English", "TOEFL", "IELTS").
- Eligibility / admin requirements (GPA, age, "Bachelor's degree", number of openings).
- Perks, benefits, company background, or vague traits ("hardworking", "team player").

NORMALIZATION RULES:
- Each skill is a specific, meaningful noun phrase in Title Case ("Data Analysis", not
  "data"). Use the common canonical name of a tool ("Power BI", "Excel", "SQL").
- No duplicates and no near-duplicates within your output.

EXAMPLE
Business function: Data & Analytics
Job: "Analyst to build Power BI dashboards, write complex SQL, clean and model data,
and present insights to stakeholders. Experience with Python and forecasting preferred."
Correct output:
{ "skills": ["Power BI", "Data Visualization", "SQL", "Data Modeling", "Data Cleaning",
  "Stakeholder Communication", "Python", "Forecasting"] }

Now extract for the posting below. Respond with JSON only:
{ "skills": ["Skill 1", "Skill 2", "Skill 3"] }"""


def _matched_function_context(state: JDState) -> str:
    name = state.get("matched_function") or ""
    definition = ""
    for f in state.get("functions", []):
        if f["name"] == name:
            definition = f.get("definition", "")
            break
    ctx = f"Business function: {name}"
    if definition:
        ctx += f"\nFunction definition: {definition}"
    return ctx


def agent2_extract(state: JDState) -> dict:
    user = f"{_matched_function_context(state)}\n\n{_jd_text(state['record'])}"
    data = json_chat(EXTRACT_SYSTEM, user)
    skills = data.get("skills", [])
    clean = [str(s).strip() for s in skills if str(s).strip()]
    return {"raw_skills": clean}
