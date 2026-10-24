import json
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

API_URL = "https://api.bodhan.ai/v1/audio/transcriptions"
MODEL = "indic-transcribe"
KEY_FILE = Path(__file__).resolve().parent.parent / "bodhan.txt"

WORKERS = 1  # concurrent API requests; the API rate-limits (429) at 4
RETRIES = 5  # extra attempts on 429 / 5xx / network errors
BACKOFF = 5  # seconds before the first retry, doubled each attempt
MAX_WAIT = 60  # cap on a single retry wait
RETRY_AFTER_MAX = 300  # cap on a wait the server asks for (Retry-After); above MAX_WAIT so we don't retry early
TIMEOUT = 60  # seconds per request

# Languages accepted by the Bodhan speech-to-text API
LANGUAGES = {
    "as": "Assamese",
    "bn": "Bengali",
    "bhb": "Bhili",
    "bho": "Bhojpuri",
    "brx": "Bodo",
    "doi": "Dogri",
    "en": "English",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ks": "Kashmiri",
    "kok": "Konkani",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sat": "Santali",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}


class FatalASRError(RuntimeError):
    """An error that will fail every chunk (bad key, no credit), so the whole job stops."""


def api_key(service: str) -> str:
    """Bodhan key for `service` ("asr" or "translate"): env BODHAN_<SERVICE>_KEY, else the
    "<service>:<key>" line in bodhan.txt."""
    env = f"BODHAN_{service.upper()}_KEY"
    key = os.environ.get(env, "").strip()
    if not key and KEY_FILE.exists():
        for line in KEY_FILE.read_text().splitlines():
            label, sep, value = line.partition(":")
            if sep and label.strip().lower() == service:
                key = value.strip()
                break
    if not key:
        raise RuntimeError(f"No Bodhan {service} key: set {env} or add a '{service}:<key>' line to {KEY_FILE.name}")
    return key


def transcribe_chunks(jdir: Path, chunks: list[dict], language: str, progress=None) -> int:
    """Fill chunk["text"] via the Bodhan API for every chunk without text, or whose last attempt failed; chunks
    already transcribed are kept, so a retry only sends the rest. Returns the number of failed chunks.
    `progress()` is called after each chunk, so the caller can publish results as they arrive. chunks.json
    is written even when a fatal error stops the run, so a retry keeps what arrived."""
    key = api_key("asr")
    todo = [c for c in chunks if c.get("text") is None or c.get("error")]
    paths = _cut_chunks(jdir, todo)
    lock = threading.Lock()  # chunks are changed and reported one at a time, even with several workers

    def work(item):
        chunk, path = item
        error = None
        try:
            text = _transcribe_one(path, language, key)
        except FatalASRError:
            raise
        except Exception as exc:
            text, error = None, str(exc)
        with lock:
            chunk["text"] = text
            chunk.pop("error", None)
            if error:
                chunk["error"] = error
            if progress:
                progress()

    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(work, zip(todo, paths)))
    finally:
        (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    return sum(1 for c in chunks if c.get("error"))


def _cut_chunks(jdir: Path, chunks: list[dict]) -> list[Path]:
    """Write each chunk's [cut_start, cut_end] of vocals_16k.wav to chunks/<id>.wav."""
    out_dir = jdir / "chunks"
    out_dir.mkdir(exist_ok=True)

    with wave.open(str(jdir / "vocals_16k.wav"), "rb") as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    width = params.sampwidth * params.nchannels
    sr = params.framerate

    paths = []
    for c in chunks:
        a, b = int(c["cut_start"] * sr), int(c["cut_end"] * sr)
        path = out_dir / f"{c['id']:04d}.wav"
        with wave.open(str(path), "wb") as o:
            o.setnchannels(params.nchannels)
            o.setsampwidth(params.sampwidth)
            o.setframerate(sr)
            o.writeframes(frames[a * width : b * width])
        paths.append(path)
    return paths


def _transcribe_one(path: Path, language: str, key: str) -> str:
    error = "unknown error"
    for attempt in range(RETRIES + 1):
        wait = min(BACKOFF * 2**attempt, MAX_WAIT)
        try:
            with path.open("rb") as f:
                res = requests.post(
                    API_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    data={"model": MODEL, "language": language},
                    files={"file": (path.name, f, "audio/wav")},
                    timeout=TIMEOUT,
                )
        except requests.RequestException as exc:
            error = f"request failed: {exc}"
        else:
            if res.status_code == 200:
                return res.json()["text"]
            error = f"Bodhan API {res.status_code}: {res.text[:300]}"
            if res.status_code in (401, 402, 403):
                raise FatalASRError(error)
            if res.status_code != 429 and res.status_code < 500:
                raise RuntimeError(error)
            try:  # honour the server's Retry-After (seconds) when it sends one, up to RETRY_AFTER_MAX
                wait = max(min(float(res.headers.get("Retry-After", "")), RETRY_AFTER_MAX), wait)
            except ValueError:
                pass
        if attempt < RETRIES:
            time.sleep(wait)
    raise RuntimeError(error)
