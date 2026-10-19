import json
import time
import wave
from itertools import zip_longest
from pathlib import Path

import requests

try:
    from .asr import BACKOFF, MAX_WAIT, RETRIES, api_key
except ImportError:
    from asr import BACKOFF, MAX_WAIT, RETRIES, api_key

API_URL = "https://api.bodhan.ai/v1/audio/speech"
MODEL = "indic-speak"
TIMEOUT = 120  # seconds per request

# Delivery styles the API accepts; no style = the voice's neutral reading
STYLES = [
    "AIR style news",
    "Customer Care",
    "TV style news",
    "advertisements",
    "anger",
    "children's stories",
    "disgust",
    "educational lecture",
    "fear",
    "happy",
    "news",
    "sad",
    "single person narration audiobook",
    "surprise",
]
FALLBACK_LANG = "hi"  # voice pool for target languages without their own voices (English)

# Voices by the language they were recorded in: (female, male). Any voice can read any language.
VOICES = {
    "as": (["Prastuti"], ["Ankur"]),
    "bn": (["Ishita"], ["Sourav"]),
    "brx": (["Gwrbw"], ["Sansuma"]),
    "doi": (["Preeti"], ["Sham"]),
    "gu": (["Dhara"], ["Parth"]),
    "hi": (["Kavya", "Suhani"], ["Amit"]),
    "kn": (["Deepika"], ["Adarsh"]),
    "kok": (["Anjali"], ["Sandeep"]),
    "ks": (["Zoon"], ["Ishfaq"]),
    "mai": (["Vaidehi"], ["Madhukar"]),
    "ml": (["Lakshmi"], ["Kiran"]),
    "mni": (["Thoibi"], ["Chaoba"]),
    "mr": (["Anagha"], ["Chinmay"]),
    "ne": (["Srijana"], ["Sagar"]),
    "or": (["Itishree"], ["Akash"]),
    "pa": (["Kaur"], ["Manpreet"]),
    "sa": (["Bharati"], ["Aryaman"]),
    "sat": (["Phulmani"], ["Sibu"]),
    "sd": (["Moomal"], ["Rano"]),
    "ta": (["Anitha"], ["Arun"]),
    "te": (["Sravani"], ["Vamsi"]),
    "ur": (["Saba"], ["Zaid"]),
}


class FatalTTSError(RuntimeError):
    """An error every request would hit (bad key, no credit), so the whole job stops."""


ALL_VOICES = [v for f, m in VOICES.values() for v in f + m]


def options() -> dict:
    """Voices per language and styles, for the UI."""
    return {
        "voices": {lang: {"female": f, "male": m} for lang, (f, m) in VOICES.items()},
        "fallback_lang": FALLBACK_LANG,
        "styles": STYLES,
    }


def assign_voices(speakers, lang, first=None):
    """One distinct voice per speaker. `first` (if given) goes to the first speaker; the rest come from
    the target language's voices (female, male, alternating), then every other voice in table order."""
    female, male = VOICES.get(lang) or VOICES[FALLBACK_LANG]
    pool = [first] if first else []
    pool += [v for pair in zip_longest(female, male) for v in pair if v and v not in pool]
    pool += [v for v in ALL_VOICES if v not in pool]
    return {s: pool[i % len(pool)] for i, s in enumerate(speakers)}


def synthesize_chunks(jdir: Path, chunks: list[dict], lang: str, voice: str = "", style: str = "") -> dict:
    """Read each chunk's translation aloud into tts/<id>.wav. `voice` is used for speaker 1 (others are
    auto-assigned); empty `voice` = all auto, empty `style` = neutral. Returns stats."""
    key = api_key("tts")
    out_dir = jdir / "tts"
    out_dir.mkdir(exist_ok=True)

    voices = assign_voices(sorted({c["speaker"] for c in chunks}), lang, voice or None)
    instructions = json.dumps({"lang": lang, **({"style": style} if style else {})})

    for c in chunks:
        c["tts_file"] = None
        text = c.get("translation")
        if not text:
            continue
        voice = voices[c["speaker"]]
        try:
            audio = _request(text, voice, instructions, key)
        except FatalTTSError:
            raise
        except Exception as exc:
            c["tts_error"] = str(exc)
            continue
        path = out_dir / f"{c['id']:04d}.wav"
        path.write_bytes(audio)
        c["tts_file"] = f"tts/{path.name}"
        c["tts_voice"] = voice
        c["tts_duration"] = _duration(path)

    (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    return {
        "failed": sum(1 for c in chunks if c.get("tts_error")),
        "voices": {str(s): v for s, v in voices.items()},
        "style": style or None,
    }


def _duration(path: Path):
    try:
        with wave.open(str(path), "rb") as w:
            return round(w.getnframes() / w.getframerate(), 3)
    except (wave.Error, EOFError):
        return None


def _request(text, voice, instructions, key) -> bytes:
    """POST one TTS request. Returns the WAV bytes."""
    error = "unknown error"
    payload = {"model": MODEL, "input": text, "voice": voice, "instructions": instructions}
    for attempt in range(RETRIES + 1):
        wait = min(BACKOFF * 2**attempt, MAX_WAIT)
        try:
            res = requests.post(
                API_URL,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
                timeout=TIMEOUT,
            )
        except requests.RequestException as exc:
            error = f"request failed: {exc}"
        else:
            if res.status_code == 200 and res.content[:4] == b"RIFF":
                return res.content
            error = f"Bodhan TTS {res.status_code}: {res.text[:300]}"
            if res.status_code == 200:
                raise RuntimeError(f"Bodhan TTS returned a non-WAV body: {res.text[:300]}")
            if res.status_code in (401, 402, 403):
                raise FatalTTSError(error)
            if res.status_code != 429 and res.status_code < 500:
                raise RuntimeError(error)
            try:  # honour the server's Retry-After (seconds) when it sends one
                wait = min(max(float(res.headers.get("Retry-After", "")), wait), MAX_WAIT)
            except ValueError:
                pass
        if attempt < RETRIES:
            time.sleep(wait)
    raise RuntimeError(error)
