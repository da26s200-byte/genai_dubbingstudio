"""Voice check: a small app beside the studio, for hearing the TTS voices in each language.

Pick languages; each gets a sample text of about 100 characters written by Gemma (samples.generate_text; it can be
edited or written again), and pick voices for it: Run reads the text aloud with every picked voice that has no
clip of that text yet (tts.py: Bodhan). Texts are kept in storage/voice_check/texts.json and clips in
storage/voice_check/clips/, by language, voice and text, so nothing is requested twice.

Reuses backend/ (asr.py's TTS key, samples.py's Gemma texts, translate.py's languages, tts.py)
without changing it. Start with run_voice_app.sh (port 8020)."""

import hashlib
import json
import re
import threading
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

from backend import asr, samples, translate, tts

ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = ROOT / "storage" / "voice_check"
CLIPS_DIR = STORAGE_DIR / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)
TEXTS_FILE = STORAGE_DIR / "texts.json"
CLIP_ID = re.compile(r"^[0-9a-f]{24}$")

app = FastAPI()
_texts_lock = threading.Lock()


def _load_texts() -> dict:
    try:
        return json.loads(TEXTS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _clip_id(lang: str, voice: str, text: str) -> str:
    return hashlib.sha256(json.dumps([lang, voice, text.strip()], ensure_ascii=False).encode()).hexdigest()[:24]


@app.get("/")
def index():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


@app.get("/api/options")
def options():
    """Languages (with their saved sample texts) and voices (by gender and the language they were recorded in)."""
    voices = [
        {"name": v, "gender": g, "lang": lang}
        for lang, (female, male) in tts.VOICES.items()
        for g, names in (("female", female), ("male", male))
        for v in names
    ]
    return {"languages": translate.LANGUAGES, "voices": voices, "texts": _load_texts()}


@app.post("/api/text")
def sample_text(lang: str = Body(..., embed=True)):
    """A new sample text in `lang` from Gemma; saved as that language's text."""
    if lang not in translate.LANGUAGES:
        raise HTTPException(400, f"unknown language {lang!r}")
    try:
        text = samples.generate_text(lang)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))
    with _texts_lock:
        texts = _load_texts()
        texts[lang] = text
        TEXTS_FILE.write_text(json.dumps(texts, indent=2, ensure_ascii=False))
    return {"text": text}


@app.put("/api/text")
def save_text(lang: str = Body(...), text: str = Body(...)):
    """Keep an edited sample text."""
    if lang not in translate.LANGUAGES:
        raise HTTPException(400, f"unknown language {lang!r}")
    with _texts_lock:
        texts = _load_texts()
        texts[lang] = text.strip()
        TEXTS_FILE.write_text(json.dumps(texts, indent=2, ensure_ascii=False))
    return {"ok": True}


@app.post("/api/speak")
def speak(lang: str = Body(...), voice: str = Body(...), text: str = Body(...)):
    """`text` read aloud in `lang` by `voice`; a clip made before from the same three is returned as it is."""
    if lang not in translate.LANGUAGES:
        raise HTTPException(400, f"unknown language {lang!r}")
    if voice not in tts.ALL_VOICES:
        raise HTTPException(400, f"unknown voice {voice!r}")
    if not text.strip():
        raise HTTPException(400, "no text")
    cid = _clip_id(lang, voice, text)
    path = CLIPS_DIR / f"{cid}.wav"
    if not path.exists():
        try:
            audio = tts._synthesize(text.strip(), voice, json.dumps({"lang": lang}), asr.api_key("tts"))
        except Exception as exc:
            raise HTTPException(502, str(exc))
        path.write_bytes(audio)
    return {"clip": cid, "duration": tts._duration(path)}


@app.get("/api/clips/{cid}.wav")
def clip(cid: str):
    path = CLIPS_DIR / f"{cid}.wav"
    if not CLIP_ID.match(cid) or not path.exists():
        raise HTTPException(404, "no such clip")
    return FileResponse(path, media_type="audio/wav")

