"""FastAPI entrypoint — phased 3-agent flow (upload, then run each agent in turn).

    POST /api/jobs                          -> upload functions.xlsx + jds.zip (creates job)
    POST /api/jobs/{id}/extract             -> Agent 1: align + extract (parallel)
    POST /api/jobs/{id}/normalize           -> Agent 2: embed + cluster + name
    POST /api/jobs/{id}/aggregate           -> Agent 3: year-wise counts + prevalence
    GET  /api/jobs/{id}                      -> poll status / progress
    GET  /api/jobs/{id}/download/extraction  -> extracted_skills.xlsx
    GET  /api/jobs/{id}/download/normalization-> normalized_skills.xlsx
    GET  /api/jobs/{id}/download/prevalence   -> skill_prevalence.xlsx
    GET  /api/health
    GET  /                                    -> the frontend
"""
from __future__ import annotations

import os
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import get_settings
from services.pipeline import run_aggregation, run_extraction, run_normalization, run_recluster

settings = get_settings()
app = FastAPI(title="Deloitte Skills Intelligence Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

JOBS: dict[str, dict] = {}
WORK_DIR = Path(tempfile.gettempdir()) / "skills_agent_jobs"
WORK_DIR.mkdir(exist_ok=True)
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _spawn(target, *args) -> None:
    """Run a phase in its own daemon thread so the polling endpoint is never blocked."""
    threading.Thread(target=target, args=args, daemon=True).start()


@app.get("/api/health")
def health():
    return {"configured": settings.is_configured, "model": settings.primary_model, "providers": settings.provider_names}


@app.post("/api/jobs")
async def create_job(
    functions_file: UploadFile = File(...),
    jds_zip: UploadFile = File(...),
):
    if not settings.is_configured:
        raise HTTPException(500, "No LLM provider configured (set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY).")
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "id": job_id, "status": "uploaded",
        "extract_status": "idle", "normalize_status": "idle", "aggregate_status": "idle",
        "_functions_bytes": await functions_file.read(),
        "_zip_bytes": await jds_zip.read(),
    }
    return {"job_id": job_id}


def _job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.post("/api/jobs/{job_id}/extract")
def extract(job_id: str):
    job = _job(job_id)
    if job.get("extract_status") == "running":
        return {"started": True, "already_running": True}
    job["extract_status"] = "pending"
    _spawn(run_extraction, job, str(WORK_DIR / f"{job_id}_extract.xlsx"))
    return {"started": True}


@app.post("/api/jobs/{job_id}/normalize")
def normalize(job_id: str):
    job = _job(job_id)
    if job.get("extract_status") != "done":
        raise HTTPException(400, "Run skill extraction first.")
    if job.get("normalize_status") == "running":
        return {"started": True, "already_running": True}
    job["normalize_status"] = "pending"
    _spawn(run_normalization, job, str(WORK_DIR / f"{job_id}_normalize.xlsx"))
    return {"started": True}


@app.post("/api/jobs/{job_id}/recluster")
def recluster(job_id: str, threshold: float, resolution: float | None = None):
    """Re-cluster cached embeddings at a new threshold (no re-embedding)."""
    job = _job(job_id)
    if job.get("_norm_vectors") is None:
        raise HTTPException(400, "Run normalization first.")
    if job.get("normalize_status") == "running":
        return {"started": True, "already_running": True}
    job["normalize_status"] = "pending"
    _spawn(run_recluster, job, threshold, resolution)
    return {"started": True}


@app.get("/api/jobs/{job_id}/graph.png")
def graph_png(job_id: str):
    job = _job(job_id)
    path = job.get("_norm_graph_path")
    if not path or not os.path.exists(path):
        raise HTTPException(404, "Graph not ready")
    return FileResponse(path, media_type="image/png",
                        headers={"Cache-Control": "no-store"})


@app.post("/api/jobs/{job_id}/aggregate")
def aggregate(job_id: str):
    job = _job(job_id)
    if job.get("normalize_status") != "done":
        raise HTTPException(400, "Run skill normalization first.")
    if job.get("aggregate_status") == "running":
        return {"started": True, "already_running": True}
    job["aggregate_status"] = "pending"
    _spawn(run_aggregation, job, str(WORK_DIR / f"{job_id}_prevalence.xlsx"))
    return {"started": True}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, response: Response):
    job = _job(job_id)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return {
        k: v for k, v in job.items()
        if not k.startswith("_") and not k.endswith("_path") and not k.endswith("_trace")
    }


def _download(job_id: str, status_key: str, path_key: str, filename: str):
    job = _job(job_id)
    if job.get(status_key) != "done":
        raise HTTPException(404, "Result not ready")
    path = job.get(path_key)
    if not path or not os.path.exists(path):
        raise HTTPException(404, "File missing")
    return FileResponse(path, media_type=XLSX, filename=filename)


@app.get("/api/jobs/{job_id}/download/extraction")
def dl_extract(job_id: str):
    return _download(job_id, "extract_status", "extract_path", "extracted_skills.xlsx")


@app.get("/api/jobs/{job_id}/download/normalization")
def dl_normalize(job_id: str):
    return _download(job_id, "normalize_status", "normalize_path", "normalized_skills.xlsx")


@app.get("/api/jobs/{job_id}/download/prevalence")
def dl_prevalence(job_id: str):
    return _download(job_id, "aggregate_status", "prevalence_path", "skill_prevalence.xlsx")


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
