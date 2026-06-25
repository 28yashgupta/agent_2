"""Excel outputs — one downloadable file per agent step.

Agent 1 -> extracted_skills.xlsx     (raw extracted skills)
Agent 2 -> normalized_skills.xlsx    (normalized records + cluster map)
Agent 3 -> skill_prevalence.xlsx     (per company + Combined + Volume)
"""
from __future__ import annotations

import re

import pandas as pd

BASE_COLS = ["Function Name", "CompanyName", "Country", "JobDescription",
             "JobTitle", "PostedDate", "Year"]


def extract_year(posted_date) -> str:
    if posted_date is None:
        return ""
    text = str(posted_date).strip()
    if not text or text.lower() == "nan":
        return ""
    dt = pd.to_datetime(text, errors="coerce", utc=True)
    if pd.notna(dt):
        return str(dt.year)
    m = re.search(r"\b(19|20)\d{2}\b", text)
    return m.group(0) if m else ""


def _base_row(r: dict) -> dict:
    rec = r["record"]
    return {
        "Function Name": r.get("matched_function", ""),
        "CompanyName": rec.get("CompanyName", ""),
        "Country": rec.get("Country", ""),
        "JobDescription": rec.get("JobDescription", ""),
        "JobTitle": rec.get("JobTitle", ""),
        "PostedDate": rec.get("PostedDate", ""),
        "Year": extract_year(rec.get("PostedDate", "")),
    }


def _bold_header(ws):
    from openpyxl.styles import Font
    for cell in ws[1]:
        cell.font = Font(bold=True)


def _widths(ws, widths: dict):
    for col, w in widths.items():
        ws.column_dimensions[col].width = w


# ---- Agent 1 -----------------------------------------------------------
def write_extraction_xlsx(kept: list[dict], path: str) -> None:
    cols = BASE_COLS + ["Skills extracted"]
    rows = []
    for r in kept:
        row = _base_row(r)
        row["Skills extracted"] = ", ".join(r.get("raw_skills", []))
        rows.append(row)
    df = pd.DataFrame(rows, columns=cols)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Extracted Skills")
        ws = writer.sheets["Extracted Skills"]
        _widths(ws, {"A": 22, "B": 24, "C": 16, "D": 55, "E": 30, "F": 18, "G": 8, "H": 55})
        _bold_header(ws)


# ---- Agent 2 -----------------------------------------------------------
def write_normalization_xlsx(kept: list[dict], clusters: list[dict],
                             definitions: dict, path: str) -> None:
    cols = BASE_COLS + ["Skills extracted", "Skills (raw)"]
    rows = []
    for r in kept:
        row = _base_row(r)
        row["Skills extracted"] = ", ".join(r.get("normalized_skills", []))
        row["Skills (raw)"] = ", ".join(r.get("raw_skills", []))
        rows.append(row)
    rec_df = pd.DataFrame(rows, columns=cols)

    cl = sorted(clusters, key=lambda c: -c["size"])
    cl_df = pd.DataFrame(
        [{"Normalized Skill": c["name"],
          "Original Skills": ", ".join(c["members"]),
          "Cluster Size": c["size"]} for c in cl],
        columns=["Normalized Skill", "Original Skills", "Cluster Size"],
    )

    def_df = pd.DataFrame(
        [{"Skill": s, "Definition": d} for s, d in sorted(definitions.items())],
        columns=["Skill", "Definition"],
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        rec_df.to_excel(writer, index=False, sheet_name="Normalized Records")
        ws1 = writer.sheets["Normalized Records"]
        _widths(ws1, {"A": 22, "B": 24, "C": 16, "D": 50, "E": 30, "F": 18, "G": 8, "H": 48, "I": 48})
        _bold_header(ws1)

        cl_df.to_excel(writer, index=False, sheet_name="Clusters")
        ws2 = writer.sheets["Clusters"]
        _widths(ws2, {"A": 30, "B": 70, "C": 12})
        _bold_header(ws2)

        def_df.to_excel(writer, index=False, sheet_name="Definitions")
        ws3 = writer.sheets["Definitions"]
        _widths(ws3, {"A": 32, "B": 80})
        _bold_header(ws3)


# ---- Agent 3 -----------------------------------------------------------
def _safe_sheet_name(name: str, used: set) -> str:
    clean = re.sub(r"[:\\/?*\[\]]", " ", str(name)).strip() or "Company"
    clean = clean[:28]
    candidate, i = clean, 1
    while candidate.lower() in used:
        candidate = f"{clean[:25]} {i}"
        i += 1
    used.add(candidate.lower())
    return candidate


def _col_letter(idx1: int) -> str:
    s = ""
    while idx1:
        idx1, rem = divmod(idx1 - 1, 26)
        s = chr(65 + rem) + s
    return s


_CAT_FILL = {"Emerging": "C8E6A0", "Stable": "CFE3F5", "Declining": "F6C9C2",
             "Low volume": "ECECE9"}


def _write_prevalence_sheet(writer, sheet_name: str, rows: list, all_years: list):
    from openpyxl.formatting.rule import DataBarRule
    from openpyxl.styles import PatternFill

    # Two columns per year: count (#) and prevalence (%).
    year_cols = []
    for y in all_years:
        year_cols += [f"{y} #", f"{y} %"]
    columns = (["Function", "Skill"] + year_cols
               + ["Prevalence", "Score", "Slope/yr",
                  "Stats Category", "LLM Category", "LLM Note", "Mentions"])
    records = []
    for r in rows:
        rec = {"Function": r["function"], "Skill": r["skill"]}
        for y in all_years:
            rec[f"{y} #"] = r["year_counts"].get(y, None)
            rec[f"{y} %"] = r["year_prev"].get(y, None)
        rec["Prevalence"] = r["prevalence"]
        rec["Score"] = r["score"]
        rec["Slope/yr"] = r.get("slope", 0)
        rec["Stats Category"] = r.get("stat_category", "")
        rec["LLM Category"] = r.get("llm_category", "—")
        rec["LLM Note"] = r.get("llm_note", "")
        rec["Mentions"] = r["mentions"]
        records.append(rec)

    df = pd.DataFrame(records, columns=columns)
    df.to_excel(writer, index=False, sheet_name=sheet_name)
    ws = writer.sheets[sheet_name]

    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 32
    n_year_cols = len(year_cols)
    for i in range(n_year_cols):
        ws.column_dimensions[_col_letter(3 + i)].width = 8
    prev_idx = 3 + n_year_cols             # Prevalence (1-based)
    score_idx = prev_idx + 1               # Score
    slope_idx = prev_idx + 2               # Slope/yr
    stat_idx = prev_idx + 3                # Stats Category
    llm_idx = prev_idx + 4                 # LLM Category
    note_idx = prev_idx + 5                # LLM Note
    ws.column_dimensions[_col_letter(prev_idx)].width = 12
    ws.column_dimensions[_col_letter(score_idx)].width = 8
    ws.column_dimensions[_col_letter(slope_idx)].width = 9
    ws.column_dimensions[_col_letter(stat_idx)].width = 15
    ws.column_dimensions[_col_letter(llm_idx)].width = 15
    ws.column_dimensions[_col_letter(note_idx)].width = 36
    ws.column_dimensions[_col_letter(note_idx + 1)].width = 10
    _bold_header(ws)

    pct_year_cols = [3 + i for i in range(n_year_cols) if i % 2 == 1]  # the "%" of each pair
    for row_i in range(2, len(records) + 2):
        for c in pct_year_cols + [prev_idx]:
            cell = ws.cell(row=row_i, column=c)
            if cell.value is not None:
                cell.number_format = '0.0"%"'
        for c in (stat_idx, llm_idx):
            cell = ws.cell(row=row_i, column=c)
            fill = _CAT_FILL.get(cell.value)
            if fill:
                cell.fill = PatternFill("solid", fgColor=fill)

    if records:
        score_letter = _col_letter(score_idx)
        rng = f"{score_letter}2:{score_letter}{len(records) + 1}"
        ws.conditional_formatting.add(
            rng, DataBarRule(start_type="num", start_value=0, end_type="num",
                             end_value=100, color="86BC25"))


def write_prevalence_workbook(scopes: list, volume_rows: list, all_years: list, path: str) -> None:
    used = set()
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for label, rows in scopes:
            _write_prevalence_sheet(writer, _safe_sheet_name(label, used), rows, all_years)
        vdf = pd.DataFrame(volume_rows, columns=["Company", "Function", "Year", "Postings"])
        vdf.to_excel(writer, index=False, sheet_name="Volume")
        vws = writer.sheets["Volume"]
        _widths(vws, {"A": 26, "B": 24, "C": 8, "D": 12})
        _bold_header(vws)
