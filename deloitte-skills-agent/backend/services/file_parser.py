"""Parse the two uploaded files into clean Python structures.

1. Functions Excel  -> [{"name": ..., "definition": ...}, ...]
2. JDs zip          -> [{"JobTitle", "JobDescription", "CompanyName",
                          "Country", "PostedDate"}, ...]

Column matching is tolerant of spacing / casing differences.
"""
from __future__ import annotations

import io
import os
import zipfile

import pandas as pd

# Canonical JD output column -> list of accepted source header variants.
JD_COLUMN_ALIASES: dict[str, list[str]] = {
    "JobTitle": ["jobtitle", "job title", "title", "role"],
    "JobDescription": ["jobdescription", "job description", "description", "jd"],
    "CompanyName": ["companyname", "company name", "company", "employer"],
    "Country": ["country", "location country", "geo"],
    "PostedDate": ["posteddate", "posted date", "date", "posting date"],
}


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    norm = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in norm:
            return norm[cand]
    return None


# --------------------------------------------------------------------------
# Functions file
# --------------------------------------------------------------------------
def parse_functions(file_bytes: bytes) -> list[dict]:
    df = pd.read_excel(io.BytesIO(file_bytes))
    name_col = _find_column(df, ["function name", "functionname", "function"])
    def_col = _find_column(df, ["definition", "description", "function definition"])

    if name_col is None:
        raise ValueError(
            "Functions file must have a 'Function name' column. "
            f"Found columns: {list(df.columns)}"
        )

    functions = []
    for _, row in df.iterrows():
        name = str(row[name_col]).strip()
        if not name or name.lower() == "nan":
            continue
        definition = ""
        if def_col is not None:
            definition = str(row[def_col]).strip()
            if definition.lower() == "nan":
                definition = ""
        functions.append({"name": name, "definition": definition})

    if not functions:
        raise ValueError("No functions found in the Functions file.")
    return functions


# --------------------------------------------------------------------------
# JDs zip
# --------------------------------------------------------------------------
def _read_tabular(name: str, data: bytes) -> pd.DataFrame | None:
    lower = name.lower()
    try:
        if lower.endswith(".csv"):
            return pd.read_csv(io.BytesIO(data))
        if lower.endswith((".xlsx", ".xls")):
            return pd.read_excel(io.BytesIO(data))
    except Exception:
        return None
    return None


def parse_jds(zip_bytes: bytes) -> list[dict]:
    records: list[dict] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("__MACOSX") or "/." in name:
                continue
            df = _read_tabular(name, zf.read(name))
            if df is None or df.empty:
                continue

            # Map each accepted source column to our canonical name.
            resolved = {
                out_col: _find_column(df, aliases)
                for out_col, aliases in JD_COLUMN_ALIASES.items()
            }
            if resolved["JobTitle"] is None and resolved["JobDescription"] is None:
                # Not a JD file we understand; skip it.
                continue

            # Fallback company = the file's name without folders/extension,
            # used whenever a row has no CompanyName of its own.
            file_company = os.path.splitext(os.path.basename(name))[0].strip()

            for _, row in df.iterrows():
                rec = {}
                for out_col, src_col in resolved.items():
                    val = "" if src_col is None else row[src_col]
                    val = "" if pd.isna(val) else str(val).strip()
                    rec[out_col] = val
                # If no company was found in the file, use the filename.
                if not rec.get("CompanyName"):
                    rec["CompanyName"] = file_company
                # Need at least a title or a description to be useful.
                if rec.get("JobTitle") or rec.get("JobDescription"):
                    rec["_source_file"] = name
                    records.append(rec)

    if not records:
        raise ValueError(
            "No job descriptions found in the zip. Each file should contain "
            "'JobTitle' and 'JobDescription' columns."
        )
    return records
