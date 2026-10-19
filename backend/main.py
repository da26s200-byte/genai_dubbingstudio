import json
import mimetypes
import re
import shutil
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import torch
from fastapi import Body, FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from demucs.api import Separator
from demucs.audio import save_audio

try:
    from . import asr, diarization, dubbing, translate, tts
except ImportError:
    import asr
    import diarization
    import dubbing
    import translate
    import tts

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
STORAGE_DIR.mkdir(exist_ok=True)

FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: dict[str, dict] = {}

_separator: Separator | None = None


def get_separator() -> Separator:
    global _separator
    if _separator is None:
        _separator = Separator(model="htdemucs", device=DEVICE)
    return _separator


def job_dir(job_id: str) -> Path:
    return STORAGE_DIR / job_id


@app.get("/languages")
async def languages():
    return {
        "asr": [{"code": code, "name": name} for code, name in asr.LANGUAGES.items()],
        "translation": [{"code": code, "name": name} for code, name in translate.LANGUAGES.items()],
    }


@app.get("/tts-options")
async def tts_options():
    return tts.options()


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    language: str = Form(...),
    target_language: str = Form(...),
    voice: str = Form(""),
    style: str = Form(""),
):
    if language not in asr.LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported language: {language}")
    if target_language not in translate.LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported target language: {target_language}")
    if voice and voice not in tts.ALL_VOICES:
        raise HTTPException(status_code=400, detail=f"unknown voice: {voice}")
    if style and style not in tts.STYLES:
        raise HTTPException(status_code=400, detail=f"unknown style: {style}")
    try:
        # fail before the slow stages if a key is missing
        asr.api_key("asr")
        asr.api_key("translate")
        asr.api_key("tts")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    job_id = uuid.uuid4().hex
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)

    video_path = jdir / f"input{Path(file.filename).suffix or '.mp4'}"
    with video_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {"status": "uploaded"}

    try:
        process(job_id, video_path, jdir, language, target_language, voice, style)
    except Exception as exc:
        jobs[job_id] = {"status": "error", "error": str(exc)}
        raise HTTPException(status_code=500, detail=str(exc))

    return jobs[job_id]


def process(
    job_id: str, video_path: Path, jdir: Path, language: str, target_language: str, voice: str = "", style: str = ""
):
    jobs[job_id] = {"status": "extracting_audio"}

    audio_path = jdir / "audio.wav"
    import subprocess

    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-i",
            str(video_path),
            "-ac",
            "2",
            "-ar",
            "44100",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )

    jobs[job_id] = {"status": "separating"}

    start = time.perf_counter()
    separator = get_separator()
    _, separated = separator.separate_audio_file(audio_path)
    elapsed = time.perf_counter() - start

    vocals_path = jdir / "vocals.wav"
    bg_path = jdir / "bg_noise.wav"

    save_audio(separated["vocals"], str(vocals_path), samplerate=separator.samplerate)

    bg_stems = [separated[name] for name in separated if name != "vocals"]
    bg_sum = bg_stems[0]
    for stem in bg_stems[1:]:
        bg_sum = bg_sum + stem
    save_audio(bg_sum, str(bg_path), samplerate=separator.samplerate)

    jobs[job_id] = {"status": "diarizing"}

    start = time.perf_counter()
    turns = diarization.diarize_vocals(jdir, vocals_path, FFMPEG_BIN)

    jobs[job_id] = {"status": "chunking"}

    chunks = diarization.make_chunks(jdir, turns)
    diarization_elapsed = time.perf_counter() - start

    jobs[job_id] = {"status": "transcribing"}

    start = time.perf_counter()
    asr_failed = asr.transcribe_chunks(jdir, chunks, language)
    asr_elapsed = time.perf_counter() - start

    jobs[job_id] = {"status": "translating"}

    start = time.perf_counter()
    tr = translate.translate_chunks(jdir, chunks, language, target_language)
    translation_elapsed = time.perf_counter() - start

    jobs[job_id] = {"status": "synthesizing"}

    start = time.perf_counter()
    speech = tts.synthesize_chunks(jdir, chunks, target_language, voice, style)
    tts_elapsed = time.perf_counter() - start

    jobs[job_id] = {"status": "dubbing"}

    start = time.perf_counter()
    dub = dubbing.build_dub(jdir, chunks, video_path, FFMPEG_BIN)
    dub_elapsed = time.perf_counter() - start

    jobs[job_id] = {
        "status": "done",
        "job_id": job_id,
        "language": language,
        "target_language": target_language,
        "elapsed_seconds": round(elapsed, 2),
        "diarization_seconds": round(diarization_elapsed, 2),
        "asr_seconds": round(asr_elapsed, 2),
        "asr_failed": asr_failed,
        "translation_seconds": round(translation_elapsed, 2),
        "translation_failed": tr["failed"],
        "translation_requests": tr["requests"],
        "translation_rate_limits": tr["rate_limits"],
        "tts_seconds": round(tts_elapsed, 2),
        "tts_failed": speech["failed"],
        "tts_voices": speech["voices"],
        "tts_style": speech["style"],
        "dub_seconds": round(dub_elapsed, 2),
        "dub": dub,
        "dubbed_audio_url": f"/download/{job_id}/dubbed_audio",
        "dubbed_vocals_url": f"/download/{job_id}/dubbed_vocals",
        "dubbed_video_url": f"/download/{job_id}/dubbed_video",
        "vocals_url": f"/download/{job_id}/vocals",
        "bg_noise_url": f"/download/{job_id}/bg_noise",
        "diarization_url": f"/download/{job_id}/diarization",
        "chunks_url": f"/download/{job_id}/chunks",
        "pauses_url": f"/download/{job_id}/pauses",
        "num_speakers": len({t[0] for t in turns}),
        "chunks": chunks,
    }


@app.get("/status/{job_id}")
async def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="job not found")
    return jobs[job_id]


@app.get("/download/{job_id}/{stem}")
async def download(job_id: str, stem: str):
    if stem == "input":  # the original upload, whatever its extension
        path = next(job_dir(job_id).glob("input.*"), None)
        if path is None:
            raise HTTPException(status_code=404, detail="file not found")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type, filename=path.name)
    if stem in ("vocals", "bg_noise", "dubbed_audio", "dubbed_vocals"):
        filename, media_type = f"{stem}.wav", "audio/wav"
    elif stem == "dubbed_video":
        filename, media_type = "dubbed.mp4", "video/mp4"
    elif stem in ("diarization", "chunks", "pauses"):
        filename, media_type = f"{stem}.json", "application/json"
    else:
        raise HTTPException(status_code=400, detail="invalid stem")
    path = job_dir(job_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type=media_type, filename=filename)


@app.get("/download/{job_id}/tts/{chunk_id}")
async def download_tts(job_id: str, chunk_id: int):
    path = job_dir(job_id) / "tts" / f"{chunk_id:04d}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


# --- Debug: re-fit the dub of a finished job with other FitParams, from the stored TTS clips (no API calls) ---

JOB_ID = re.compile(r"^[0-9a-f]{32}$")
DEBUG_FILES = {"dubbed_audio.wav", "dubbed_vocals.wav", "dubbed.mp4", "fit.json", "params.json"}


def _debug_job_dir(job_id: str) -> Path:
    jdir = job_dir(job_id)
    if not JOB_ID.match(job_id) or not (jdir / "chunks.json").exists() or not (jdir / "tts").is_dir():
        raise HTTPException(status_code=404, detail="no finished run with TTS for this job")
    return jdir


@app.get("/debug/jobs")
def debug_jobs():
    """Finished runs that have stored TTS clips, newest first."""
    runs = []
    for d in sorted(STORAGE_DIR.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        if JOB_ID.match(d.name) and (d / "chunks.json").exists() and (d / "tts").is_dir():
            runs.append(
                {
                    "job_id": d.name,
                    "modified": datetime.fromtimestamp(d.stat().st_mtime).isoformat(timespec="seconds"),
                    "chunks": len(json.loads((d / "chunks.json").read_text())),
                }
            )
    return runs[:20]


@app.get("/debug/job/{job_id}")
def debug_job(job_id: str):
    """State of a run: its chunks (with the pipeline's fit), default and last-used debug params."""
    jdir = _debug_job_dir(job_id)
    debug_dir = jdir / "debug"
    last = debug_dir / "params.json"
    return {
        "job_id": job_id,
        "chunks": json.loads((jdir / "chunks.json").read_text()),
        "defaults": asdict(dubbing.FitParams()),
        "last_params": json.loads(last.read_text()) if last.exists() else None,
        "input_url": f"/download/{job_id}/input",
        "dubbed_audio_url": f"/download/{job_id}/dubbed_audio" if (jdir / "dubbed_audio.wav").exists() else None,
        "debug_audio_url": (
            f"/debug/file/{job_id}/dubbed_audio.wav" if (debug_dir / "dubbed_audio.wav").exists() else None
        ),
    }


@app.post("/debug/refit/{job_id}")
def debug_refit(job_id: str, body: dict = Body(default={})):
    """Re-run only the dubbing stage with the given params. Outputs go to <job>/debug/; the run's own
    outputs and chunks.json are left as they are."""
    jdir = _debug_job_dir(job_id)
    params = dubbing.params_from(body.get("params"))
    chunks = json.loads((jdir / "chunks.json").read_text())
    video = next(jdir.glob("input.*"), None)
    write_video = bool(body.get("write_video")) and video is not None

    start = time.perf_counter()
    stats = dubbing.build_dub(
        jdir, chunks, video, FFMPEG_BIN, params, out_dir=jdir / "debug", write_video=write_video, write_chunks=False
    )
    elapsed = time.perf_counter() - start

    debug_dir = jdir / "debug"
    (debug_dir / "params.json").write_text(json.dumps(asdict(params), indent=2))
    fits = [{"id": c["id"], "dub": c.get("dub"), "dub_error": c.get("dub_error")} for c in chunks]
    (debug_dir / "fit.json").write_text(json.dumps({"stats": stats, "chunks": fits}, indent=2))

    t = int(time.time())
    return {
        "stats": stats,
        "seconds": round(elapsed, 2),
        "chunks": chunks,
        "dubbed_audio_url": f"/debug/file/{job_id}/dubbed_audio.wav?t={t}",
        "dubbed_video_url": f"/debug/file/{job_id}/dubbed.mp4?t={t}" if write_video else None,
    }


@app.get("/debug/file/{job_id}/{name}")
def debug_file(job_id: str, name: str):
    path = _debug_job_dir(job_id) / "debug" / name
    if name not in DEBUG_FILES or not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type=mimetypes.guess_type(name)[0] or "application/octet-stream", filename=name)


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent.parent / "ui", html=True), name="ui")
