import json
import time
import wave
from itertools import zip_longest
from pathlib import Path

import requests

try:
    from .asr import BACKOFF, MAX_WAIT, RETRIES, RETRY_AFTER_MAX, api_key
except ImportError:
    from asr import BACKOFF, MAX_WAIT, RETRIES, RETRY_AFTER_MAX, api_key

API_URL = "https://api.bodhan.ai/v1/audio/speech"
MODEL = "indic-speak"
TIMEOUT = 120  # seconds per request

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


# Speaking styles the API accepts in `instructions` (console.bodhan.ai/api-docs); none sent = neutral reading
STYLES = [
    "news",
    "AIR style news",
    "TV style news",
    "educational lecture",
    "single person narration audiobook",
    "children's stories",
    "advertisements",
    "Customer Care",
    "happy",
    "sad",
    "anger",
    "fear",
    "surprise",
    "disgust",
]


class FatalTTSError(RuntimeError):
    """An error every request would hit (bad key, no credit), so the whole job stops."""


ALL_VOICES = [v for f, m in VOICES.values() for v in f + m]


def options() -> dict:
    """Voices per language, for the UI."""
    return {
        "voices": {lang: {"female": f, "male": m} for lang, (f, m) in VOICES.items()},
        "fallback_lang": FALLBACK_LANG,
        "styles": STYLES,
    }


def assign_voices(speakers, lang, chosen=None):
    """A voice per speaker. Speakers in `chosen` ({speaker: voice}) keep that voice; the others get distinct
    voices not already chosen: the target language's voices first (female, male, alternating), then every
    other voice in table order."""
    chosen = {s: v for s, v in (chosen or {}).items() if s in speakers and v}
    female, male = VOICES.get(lang) or VOICES[FALLBACK_LANG]
    pool = [v for pair in zip_longest(female, male) for v in pair if v]
    pool += [v for v in ALL_VOICES if v not in pool]
    free = [v for v in pool if v not in chosen.values()] or pool
    out, i = {}, 0
    for s in speakers:
        if s in chosen:
            out[s] = chosen[s]
        else:
            out[s] = free[i % len(free)]
            i += 1
    return out


def synthesize_chunks(
    jdir: Path,
    chunks: list[dict],
    lang: str,
    voices: dict | None = None,
    progress=None,
    style: str | None = None,
    reuse: bool = False,
) -> dict:
    """Read each chunk's translation aloud into tts/<id>.wav. `voices` maps speaker -> voice (speakers left
    out are assigned automatically); `style` is one of STYLES, or None for the neutral reading. With `reuse`,
    clips already made from the same text with the same voice and style are kept (a clip from before tts_text
    was stored counts as made from the current text), so a retry only requests the failed or missing
    ones. `progress()` is called once after the reset and then after each chunk with a translation. chunks.json
    is written even when a fatal error stops the run. Returns stats."""
    key = api_key("tts")
    out_dir = jdir / "tts"
    out_dir.mkdir(exist_ok=True)

    voices = assign_voices(sorted({c["speaker"] for c in chunks}), lang, voices)
    instructions = json.dumps({"lang": lang, **({"style": style} if style else {})})

    for c in chunks:
        # a job can be re-voiced; drop the previous synthesis results first, unless reusable
        if (
            reuse
            and c.get("tts_file")
            and (jdir / c["tts_file"]).exists()
            and c.get("tts_voice") == voices[c["speaker"]]
            and "tts_style" in c
            and c["tts_style"] == style
            and c.get("tts_text", c.get("translation")) == c.get("translation")
        ):
            continue
        for k in ("tts_error", "tts_voice", "tts_duration", "tts_style", "tts_text"):
            c.pop(k, None)
        c["tts_file"] = None
    if progress:
        progress()

    try:
        for c in chunks:
            text = c.get("translation")
            if not text or c["tts_file"]:
                continue
            voice = voices[c["speaker"]]
            try:
                audio = _request(text, voice, instructions, key)
            except FatalTTSError:
                raise
            except Exception as exc:
                c["tts_error"] = str(exc)
            else:
                path = out_dir / f"{c['id']:04d}.wav"
                path.write_bytes(audio)
                c["tts_file"] = f"tts/{path.name}"
                c["tts_voice"] = voice
                c["tts_style"] = style
                c["tts_text"] = text
                c["tts_duration"] = _duration(path)
            if progress:
                progress()
    finally:
        (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    return {
        "failed": sum(1 for c in chunks if c.get("tts_error")),
        "voices": {str(s): v for s, v in voices.items()},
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
            try:  # honour the server's Retry-After (seconds) when it sends one, up to RETRY_AFTER_MAX
                wait = max(min(float(res.headers.get("Retry-After", "")), RETRY_AFTER_MAX), wait)
            except ValueError:
                pass
        if attempt < RETRIES:
            time.sleep(wait)
    raise RuntimeError(error)
