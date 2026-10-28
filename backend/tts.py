import json
import time
import wave
from itertools import zip_longest
from pathlib import Path

import requests

try:
    from . import gender
    from .asr import BACKOFF, MAX_WAIT, RETRIES, RETRY_AFTER_MAX, api_key
except ImportError:
    import gender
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


def assign_voices(speakers, lang, chosen=None, genders=None):
    """A voice per speaker. Speakers in `chosen` ({speaker: voice}) keep that voice. Speakers of known gender
    in `genders` ({speaker: "female" | "male"}) get distinct unused voices of that gender: the target
    language's first, then other languages'; they're reused only once all of that gender are taken. The others
    get distinct voices not already taken: the target language's voices first (female, male, alternating),
    then every other voice in table order."""
    chosen = {s: v for s, v in (chosen or {}).items() if s in speakers and v}
    genders = genders or {}
    female, male = VOICES.get(lang) or VOICES[FALLBACK_LANG]
    out, taken = dict(chosen), set(chosen.values())
    for s in speakers:
        g = genders.get(s)
        if s in chosen or g not in ("female", "male"):
            continue
        own = female if g == "female" else male
        k = 0 if g == "female" else 1
        pool = own + [v for pair in VOICES.values() for v in pair[k] if v not in own]
        out[s] = next((v for v in pool if v not in taken), pool[len(taken & set(pool)) % len(pool)])
        taken.add(out[s])
    pool = [v for pair in zip_longest(female, male) for v in pair if v]
    pool += [v for v in ALL_VOICES if v not in pool]
    free = [v for v in pool if v not in taken] or pool
    i = 0
    for s in speakers:
        if s not in out:
            out[s] = free[i % len(free)]
            i += 1
    return {s: out[s] for s in speakers}


def suggest_voices(jdir: Path, speakers, lang, chosen=None) -> dict:
    """What the UI shows per speaker, as {"1": voice}: `assign_voices` using the run's detected genders, except
    that a speaker whose gender couldn't be told (and who has no chosen voice) gets None: the user picks."""
    details = gender.load_details(jdir)
    voices = assign_voices(speakers, lang, chosen, gender.load(jdir))
    return {
        str(s): None if details.get(s, {}).get("gender") == "unknown" and s not in (chosen or {}) else v
        for s, v in voices.items()
    }


def synthesize_chunks(
    jdir: Path,
    chunks: list[dict],
    lang: str,
    voices: dict | None = None,
    progress=None,
    style: str | None = None,
    reuse: bool = False,
    only: set[int] | None = None,
) -> dict:
    """Read each chunk's translation aloud into tts/<id>.wav. `voices` maps speaker -> voice (speakers left
    out are assigned automatically); `style` is one of STYLES, or None for the neutral reading. With `reuse`,
    clips already made from the same text with the same voice and style are kept (a clip from before tts_text
    was stored counts as made from the current text), so a retry only requests the failed or missing
    ones. `only`: chunk ids, to read just those (an edited segment); the others are left as they are.
    `progress()` is called once after the reset and then after each chunk with a translation. chunks.json
    is written even when a fatal error stops the run. Returns stats."""
    key = api_key("tts")
    out_dir = jdir / "tts"
    out_dir.mkdir(exist_ok=True)

    voices = assign_voices(sorted({c["speaker"] for c in chunks}), lang, voices, gender.load(jdir))
    instructions = json.dumps({"lang": lang, **({"style": style} if style else {})})

    for c in chunks:
        if only is not None and c["id"] not in only:
            continue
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
            if not text or c.get("tts_file") or (only is not None and c["id"] not in only):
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
