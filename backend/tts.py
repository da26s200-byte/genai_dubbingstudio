import io
import json
import time
import wave
from itertools import zip_longest
from pathlib import Path

import numpy as np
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

# The API reads text over this many characters badly, so longer text is split and its clips joined
MAX_TTS_CHARS = 200
MIN_SPLIT_CHARS = 40  # minimum left-piece length when searching backward for punctuation
SENTENCE_PAUSE_S = 0.18  # silence inserted at sentence-ending punctuation splits
CLAUSE_PAUSE_S = 0.09  # silence inserted at clause punctuation splits
SENTENCE_END = set("।॥.?!۔؟᱾᱿꯫…")  # danda, double danda, Latin, Urdu, Ol Chiki, Meitei Mayek
CLAUSE = set(",;:،؛—–")
CLOSERS = set("\"'”’)]")  # quotes / brackets right after a mark stay with the left piece
# Joining pieces: edge silence is always trimmed (as dubbing's cadence trim); then a fixed pause is put at a
# split at punctuation, or the pieces are crossfaded when it was between words
SILENCE_DB = -35.0  # frames this far below the clip's 95th-percentile RMS are silent
SILENCE_FRAME = 0.01  # seconds per RMS frame
EDGE_PAD_S = 0.02  # silence kept at each trimmed edge
CROSSFADE_S = 0.01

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
                audio = _synthesize(text, voice, instructions, key)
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


def _synthesize(text, voice, instructions, key) -> bytes:
    """WAV bytes for `text`. Text over MAX_TTS_CHARS is split (`_split`), each piece requested on its own and
    the clips joined back into one (`_join`). Any piece failing fails the whole text."""
    pieces = _split(text.strip())
    if len(pieces) == 1:
        return _request(text, voice, instructions, key)
    clips = [_request(p, voice, instructions, key) for p, _ in pieces]
    return _join(clips, [kind for _, kind in pieces[:-1]])


def _split(text) -> list[tuple[str, str]]:
    """Greedy pieces of at most MAX_TTS_CHARS: returns [(piece, split_kind), ...], where split_kind is how the
    split after the piece was made: 'sentence', 'clause' or 'word' (the last piece's is 'none')."""
    pieces = []
    text = text.strip()
    while len(text) > MAX_TTS_CHARS:
        cut, kind = _split_point(text)
        pieces.append((text[:cut].strip(), kind))
        text = text[cut:].strip()
    if text:
        pieces.append((text, "none"))
    return pieces


def _split_point(text) -> tuple[int, str]:
    """Where to cut the start of `text` (longer than MAX_TTS_CHARS) and the kind of cut: after the sentence-ending
    mark closest to MAX_TTS_CHARS, else after the closest clause mark (both at least MIN_SPLIT_CHARS in, closing
    quotes / brackets kept on the left); else at the last space that fits; else (no space) at MAX_TTS_CHARS."""
    for kind, marks in (("sentence", SENTENCE_END), ("clause", CLAUSE)):
        cuts = []
        for i in range(MIN_SPLIT_CHARS, MAX_TTS_CHARS):
            if text[i] in marks and not _is_inner_dot(text, i):
                c = i + 1
                while c < len(text) and text[c] in CLOSERS and c < MAX_TTS_CHARS:
                    c += 1
                if c <= MAX_TTS_CHARS and text[:c].strip() and text[c:].strip():
                    cuts.append(c)
        if cuts:
            return max(cuts), kind
    for i in range(MAX_TTS_CHARS, 0, -1):
        if text[i].isspace() and text[:i].strip() and text[i:].strip():
            return i, "word"
    return MAX_TTS_CHARS, "word"


def _is_inner_dot(text, i) -> bool:
    """A "." that doesn't end a sentence: a decimal point (3.5), or after a lone Latin letter (an initial)."""
    if text[i] != ".":
        return False
    if 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
        return True
    return i > 0 and text[i - 1].isascii() and text[i - 1].isalpha() and (i == 1 or not text[i - 2].isalpha())


def _join(clips, kinds) -> bytes:
    """One WAV from the pieces' clips. At every boundary (`kinds[k]`, between clip k and k+1) the trailing silence
    of the left clip and the leading silence of the right one are trimmed to EDGE_PAD_S. Then, after a sentence
    split, SENTENCE_PAUSE_S of silence is put between the clips; after a clause split, CLAUSE_PAUSE_S; after a
    split between words, the two are crossfaded over CROSSFADE_S, so the words don't get a pause the original
    sentence doesn't have."""
    arrays, params = [], None
    for wav in clips:
        with wave.open(io.BytesIO(wav), "rb") as w:
            p = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            frames = w.readframes(w.getnframes())
        if p[1] != 2:
            raise RuntimeError(f"Bodhan TTS returned {8 * p[1]}-bit audio, expected 16-bit")
        if params and p != params:
            raise RuntimeError(f"Bodhan TTS pieces differ in format: {params} vs {p}")
        params = p
        arrays.append(np.frombuffer(frames, dtype=np.int16).reshape(-1, p[0]).astype(np.float32))
    channels, _, sr = params
    for k in range(len(arrays) - 1):
        arrays[k] = _trim_silence(arrays[k], sr, end=True)
        arrays[k + 1] = _trim_silence(arrays[k + 1], sr, start=True)
    pauses = {"sentence": SENTENCE_PAUSE_S, "clause": CLAUSE_PAUSE_S}
    out = arrays[0]
    for k, x in enumerate(arrays[1:]):
        if kinds[k] in pauses:
            gap = np.zeros((int(round(sr * pauses[kinds[k]])), channels), dtype=np.float32)
            out = np.concatenate([out, gap, x])
            continue
        n = min(int(sr * CROSSFADE_S), len(out), len(x))
        if n:
            fade = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
            out = np.concatenate([out[:-n], out[-n:] * (1 - fade) + x[:n] * fade, x[n:]])
        else:
            out = np.concatenate([out, x])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def _trim_silence(x, sr, start=False, end=False):
    """`x` (samples × channels) with its leading and/or trailing silence cut to EDGE_PAD_S, at whole
    SILENCE_FRAME frames. Silent: frame RMS below the 95th-percentile frame's plus SILENCE_DB. A clip with no
    speech found is returned as it is."""
    hop = int(round(sr * SILENCE_FRAME))
    n = len(x) // hop
    if not n:
        return x
    rms = np.sqrt((x[: n * hop] ** 2).reshape(n, -1).mean(axis=1))
    top = float(np.percentile(rms, 95))
    idx = np.flatnonzero(rms >= top * 10 ** (SILENCE_DB / 20)) if top > 0 else []
    if not len(idx):
        return x
    pad = int(round(EDGE_PAD_S / SILENCE_FRAME))
    a = max(idx[0] - pad, 0) * hop if start else 0
    b = min(idx[-1] + 1 + pad, n) * hop if end else len(x)
    if end and b == n * hop:  # speech runs to the last whole frame: keep the partial frame after it too
        b = len(x)
    return x[a:b]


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
