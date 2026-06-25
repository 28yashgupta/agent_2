"""The state object that flows through the LangGraph pipeline.

One JDState is created per job-description record. Nodes read from it and
return partial updates that LangGraph merges back in.
"""
from __future__ import annotations

from typing import Optional, TypedDict


class FunctionDef(TypedDict):
    name: str
    definition: str


class JDState(TypedDict, total=False):
    # ---- inputs (set before the graph runs) ----
    functions: list[FunctionDef]   # the full Function reference list
    record: dict                   # raw JD row: JobTitle, JobDescription, etc.

    # ---- Agent 1 (part 1): Function Alignment ----
    aligned: bool                  # does this JD map to a known function?
    matched_function: Optional[str]
    alignment_reason: str

    # ---- Agent 1 (part 2): Skill Extraction ----
    raw_skills: list[str]          # [S1, S2, ... Sn] extracted from the JD
