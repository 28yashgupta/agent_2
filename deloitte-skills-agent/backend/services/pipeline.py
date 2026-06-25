"""Three independently-triggered agent phases. Each runs as its own background task,
updates the shared `job` dict, and writes its own downloadable Excel.

Agent 1  run_extraction    : align + extract (parallel), skip unaligned.
Agent 2  run_normalization : embed + cluster + name (RAG).
Agent 3  run_aggregation   : year-wise counts + 0-100 prevalence per function.
"""
from __future__ import annotations

import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from agents.graph import get_graph
from agents.normalize import cluster_and_name, embed_skills
from config import get_settings
from .aggregate import build_scope_rows, collect_years
from .file_parser import parse_functions, parse_jds
from .graph_render import render_graph_png
from .output_writer import (
    extract_year, write_extraction_xlsx, write_normalization_xlsx,
    write_prevalence_workbook,
)
from .trend import llm_categories

_settings = get_settings()


# ---------- Agent 1 ----------
def run_extraction(job: dict, output_path: str) -> None:
    try:
        job["extract_status"] = "running"
        job["stage"] = "parsing"
        functions = parse_functions(job["_functions_bytes"])
        records = parse_jds(job["_zip_bytes"])

        job["total"] = len(records)
        job["function_count"] = len(functions)
        job["processed"] = job["aligned"] = job["skipped"] = job["errors"] = 0
        job["stage"] = "extracting"

        graph = get_graph()
        lock = threading.Lock()
        results_by_idx: dict[int, dict] = {}

        def process(idx, rec):
            try:
                return idx, rec, graph.invoke({"functions": functions, "record": rec}), None
            except Exception as exc:
                return idx, rec, None, str(exc)

        with ThreadPoolExecutor(max_workers=_settings.MAX_WORKERS) as ex:
            futures = [ex.submit(process, i, rec) for i, rec in enumerate(records)]
            for fut in as_completed(futures):
                idx, rec, state, err = fut.result()
                with lock:
                    job["processed"] += 1
                    if err is not None:
                        job["errors"] += 1
                        if not job.get("error_sample"):
                            job["error_sample"] = err
                        print(f"[extraction] posting failed: {err}", flush=True)
                    elif state.get("aligned"):
                        job["aligned"] += 1
                        results_by_idx[idx] = {
                            "record": rec,
                            "matched_function": state.get("matched_function"),
                            "raw_skills": state.get("raw_skills", []),
                        }
                    else:
                        job["skipped"] += 1

        kept = [results_by_idx[i] for i in sorted(results_by_idx)]
        write_extraction_xlsx(kept, output_path)

        job["_kept"] = kept
        job["_functions"] = functions
        job["extract_path"] = output_path
        job["extract_preview"] = _extract_preview(kept)
        job["stage"] = "extracted"
        job["extract_status"] = "done"
    except Exception as exc:
        job["extract_status"] = "error"
        job["extract_error"] = str(exc)
        job["extract_trace"] = traceback.format_exc()


# ---------- Agent 2 ----------
def run_normalization(job: dict, output_path: str) -> None:
    try:
        job["normalize_status"] = "running"
        job["stage"] = "normalizing"
        kept = job.get("_kept", [])

        unique, seen = [], set()
        for r in kept:
            for s in r["raw_skills"]:
                if s and s.lower() not in seen:
                    seen.add(s.lower())
                    unique.append(s)
        job["unique_skills"] = len(unique)
        job["norm_pct"] = 2
        job["norm_stage"] = "Generating skill definitions"
        job["norm_detail"] = ""

        def on_define(done, total):
            job["norm_stage"] = "Generating skill definitions"
            job["norm_pct"] = 2 + int(43 * done / total)
            job["norm_detail"] = f"{done}/{total} definition batches"

        def on_embed(done, total):
            job["norm_stage"] = "Embedding skills (skill + definition)"
            job["norm_pct"] = 45 + int(15 * done / total)
            job["norm_detail"] = f"{done}/{total} embedding batches"

        # Expensive step ONCE: definitions + embeddings (skill + definition). Cached
        # on the job so thresholds can be re-tested without re-embedding.
        skills, definitions, vectors = embed_skills(unique, on_define=on_define, on_embed=on_embed)
        job["_norm_skills"] = skills
        job["_norm_vectors"] = vectors
        job["_norm_definitions"] = definitions
        job["_norm_output"] = output_path

        _cluster_apply_write(job, _settings.GRAPH_EDGE_THRESHOLD, _settings.GRAPH_RESOLUTION)

        job["norm_pct"] = 100
        job["norm_stage"] = "Done"
        job["norm_detail"] = ""
        job["stage"] = "normalized"
        job["normalize_status"] = "done"
    except Exception as exc:
        job["normalize_status"] = "error"
        job["normalize_error"] = str(exc)
        job["normalize_trace"] = traceback.format_exc()


def run_recluster(job: dict, threshold: float, resolution: float | None = None) -> None:
    """Re-cluster the CACHED embeddings at a new threshold (no re-embedding)."""
    try:
        job["normalize_status"] = "running"
        job["stage"] = "reclustering"
        job["norm_pct"] = 60
        job["norm_stage"] = "Re-clustering"
        job["norm_detail"] = ""
        if job.get("_norm_vectors") is None or not len(job.get("_norm_skills", [])):
            raise RuntimeError("No cached embeddings — run normalization first.")
        res = _settings.GRAPH_RESOLUTION if resolution is None else resolution
        _cluster_apply_write(job, float(threshold), res)
        job["norm_pct"] = 100
        job["norm_stage"] = "Done"
        job["norm_detail"] = ""
        job["stage"] = "normalized"
        job["normalize_status"] = "done"
    except Exception as exc:
        job["normalize_status"] = "error"
        job["normalize_error"] = str(exc)
        job["normalize_trace"] = traceback.format_exc()


def _cluster_apply_write(job: dict, threshold: float, resolution: float) -> None:
    """Graph + community detection + naming at `threshold`, then apply, write, render."""
    skills = job["_norm_skills"]
    vectors = job["_norm_vectors"]
    definitions = job["_norm_definitions"]
    kept = job["_kept"]
    output_path = job["_norm_output"]

    job["norm_stage"] = "Clustering (Graph RAG)"
    job["norm_pct"] = max(job.get("norm_pct", 0), 62)
    job["norm_detail"] = ""

    def on_name(done, total):
        job["norm_stage"] = "Naming clusters"
        job["norm_pct"] = 70 + int(25 * done / total)
        job["norm_detail"] = f"{done}/{total} naming batches"

    mapping, clusters, index_clusters = cluster_and_name(
        skills, vectors, definitions, threshold, resolution, on_name=on_name)

    job["norm_stage"] = "Writing workbook + graph"
    job["norm_pct"] = max(job.get("norm_pct", 0), 96)
    job["norm_detail"] = ""

    for r in kept:
        out, seen_n = [], set()
        for s in r["raw_skills"]:
            name = mapping.get(s.lower(), s)
            if name.lower() not in seen_n:
                seen_n.add(name.lower())
                out.append(name)
        r["normalized_skills"] = out

    write_normalization_xlsx(kept, clusters, definitions, output_path)

    img_path = os.path.splitext(output_path)[0] + "_graph.png"
    try:
        render_graph_png(skills, vectors, index_clusters, threshold, img_path)
        job["_norm_graph_path"] = img_path
        job["graph_version"] = job.get("graph_version", 0) + 1
    except Exception as exc:
        job["graph_error"] = str(exc)

    job["_clusters"] = clusters
    job["normalize_path"] = output_path
    job["clusters"] = len(clusters)
    job["threshold"] = round(float(threshold), 3)
    job["normalize_preview"] = [
        {"name": c["name"], "members": c["members"], "size": c["size"]}
        for c in sorted(clusters, key=lambda c: -c["size"])[:40]
    ]


# ---------- Agent 3 ----------
def run_aggregation(job: dict, output_path: str) -> None:
    try:
        job["aggregate_status"] = "running"
        job["stage"] = "aggregating"
        kept = job.get("_kept", [])

        agg = [
            {
                "company": r["record"].get("CompanyName", "") or "(Unknown)",
                "function": r.get("matched_function") or "",
                "year": extract_year(r["record"].get("PostedDate", "")),
                "skills": r.get("normalized_skills", []),
            }
            for r in kept
        ]
        all_years = collect_years(agg)
        companies = sorted({r["company"] for r in agg})
        scope_inputs = [(c, [r for r in agg if r["company"] == c]) for c in companies]
        scope_inputs.append(("Combined", agg))

        scope_rows, volume_rows = [], []
        for label, recs in scope_inputs:
            rows, func_year_totals = build_scope_rows(recs)
            scope_rows.append((label, rows))
            vlabel = "(Combined)" if label == "Combined" else label
            for fn, ytotals in sorted(func_year_totals.items()):
                for yr, total in sorted(ytotals.items()):
                    volume_rows.append({"Company": vlabel, "Function": fn,
                                        "Year": yr, "Postings": total})

        _apply_llm_trend(job, scope_rows)

        write_prevalence_workbook(scope_rows, volume_rows, all_years, output_path)
        job["prevalence_path"] = output_path
        job["company_count"] = len(companies)
        job["sheet_count"] = len(companies) + 1
        combined = next((rows for lbl, rows in scope_rows if lbl == "Combined"), [])
        job["prevalence_preview"] = [
            {"function": r["function"], "skill": r["skill"],
             "score": r["score"], "slope": r["slope"],
             "stat_category": r["stat_category"],
             "llm_category": r.get("llm_category", "—")}
            for r in sorted(combined, key=lambda x: -x["score"])[:60]
        ]
        job["stage"] = "done"
        job["aggregate_status"] = "done"
    except Exception as exc:
        job["aggregate_status"] = "error"
        job["aggregate_error"] = str(exc)
        job["aggregate_trace"] = traceback.format_exc()


def _apply_llm_trend(job: dict, scope_rows: list) -> None:
    """Attach the independent LLM market-knowledge verdict to each row, in parallel."""
    for _, rows in scope_rows:
        for r in rows:
            r["llm_category"] = "—"
            r["llm_note"] = ""
    if not _settings.TREND_LLM_ENABLED:
        job["trend_total"] = job["trend_done"] = 0
        return

    targets = scope_rows
    if _settings.TREND_LLM_SCOPE == "combined":
        targets = [(lbl, rows) for lbl, rows in scope_rows if lbl == "Combined"]

    # one task per (scope, function): the LLM labels only HIGH-DEMAND skills
    min_mentions = _settings.TREND_MIN_MENTIONS
    tasks = []
    for label, rows in targets:
        by_fn: dict[str, list[dict]] = {}
        for r in rows:
            if r["mentions"] > min_mentions:        # skip low-volume → saves cost
                by_fn.setdefault(r["function"], []).append(r)
        for fn, fn_rows in by_fn.items():
            tasks.append((label, fn, fn_rows))

    job["trend_total"] = len(tasks)
    job["trend_done"] = 0
    if not tasks:
        return

    def work(label, fn, fn_rows):
        verdict = llm_categories(label, fn, [r["skill"] for r in fn_rows])
        for r in fn_rows:
            v = verdict.get(r["skill"].lower())
            if v:
                r["llm_category"] = v["category"]
                r["llm_note"] = v["note"]
        return True

    with ThreadPoolExecutor(max_workers=_settings.MAX_WORKERS) as ex:
        futures = [ex.submit(work, lbl, fn, fr) for lbl, fn, fr in tasks]
        for _ in as_completed(futures):
            job["trend_done"] += 1


def _extract_preview(kept: list[dict], limit: int = 25) -> list[dict]:
    out = []
    for r in kept[:limit]:
        rec = r["record"]
        out.append({
            "function": r.get("matched_function", ""),
            "jobTitle": rec.get("JobTitle", ""),
            "company": rec.get("CompanyName", ""),
            "skills": r.get("raw_skills", []),
        })
    return out
