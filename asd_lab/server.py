"""ASD lab server: upload a video, run detect.py on it (LatentSync venv, via run.sh), serve the result to index.html.

Separate from the app: its own folder, port and job store (asd_lab/jobs/). Run with the project venv:
    venv/bin/uvicorn --app-dir asd_lab server:app --host 0.0.0.0 --port 8100
One job runs at a time.
"""

import json
import re
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
JOBS = HERE / "jobs"
JOBS.mkdir(exist_ok=True)

app = FastAPI(title="ASD lab")
running = {}  # job id -> Popen of run.sh


def job_dir(job_id):
    d = JOBS / job_id
    if not re.fullmatch(r"[0-9a-f]{12}", job_id) or not d.is_dir():
        raise HTTPException(404, "no such job")
    return d


def log_tail(d, n=15):
    log = d / "log.txt"
    return "\n".join(log.read_text(errors="replace").splitlines()[-n:]) if log.exists() else ""


def status(d):
    meta = json.loads((d / "meta.json").read_text())
    p = d / "progress.json"
    prog = json.loads(p.read_text()) if p.exists() else {}
    proc = running.get(d.name)
    if (d / "result.json").exists():
        state = {"state": "done"}
    elif "error" in prog:
        state = {"state": "error", "error": prog["error"], "log": log_tail(d)}
    elif proc is not None and proc.poll() is None:
        state = {"state": "running", "stage": prog.get("stage", "starting"), "elapsed_s": prog.get("elapsed_s")}
    else:
        state = {"state": "error", "error": "stopped without a result", "log": log_tail(d)}
    return {"id": d.name, **meta, **state}


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/jobs")
def list_jobs():
    jobs = [status(d) for d in JOBS.iterdir() if (d / "meta.json").exists()]
    return sorted(jobs, key=lambda j: j["created"], reverse=True)


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...)):
    if any(p.poll() is None for p in running.values()):
        raise HTTPException(409, "a job is already running")
    job_id = uuid.uuid4().hex[:12]
    d = JOBS / job_id
    d.mkdir()
    suffix = Path(file.filename or "").suffix.lower()
    suffix = suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ".mp4"
    with open(d / f"input{suffix}", "wb") as f:
        shutil.copyfileobj(file.file, f)
    meta = {"name": file.filename or "video", "created": datetime.now().isoformat(timespec="seconds")}
    (d / "meta.json").write_text(json.dumps(meta))
    with open(d / "log.txt", "wb") as log:
        running[job_id] = subprocess.Popen(
            ["bash", str(HERE / "run.sh"), str(d)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    return status(d)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return status(job_dir(job_id))


@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str):
    f = job_dir(job_id) / "result.json"
    if not f.exists():
        raise HTTPException(404, "no result yet")
    return FileResponse(f, media_type="application/json")


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str):
    f = job_dir(job_id) / "preview.mp4"
    if not f.exists():
        raise HTTPException(404, "no video yet")
    return FileResponse(f, media_type="video/mp4")
