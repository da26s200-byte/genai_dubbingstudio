import json
import os
import re
import threading
import time
import unicodedata
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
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

MERGE_MAX_GAP = 0.8  # seconds: same-speaker chunks closer than this are rejoined after ASR
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PUNCT_MODEL = "google/gemini-3.5-flash-lite"
PUNCT_WINDOW = 25  # chunks per punctuation request
PUNCT_TIMEOUT = 120
PUNCT_MAX_TOKENS = 8000

PUNCT_PROMPT = """You punctuate and lightly clean raw speech-to-text transcripts in {language}.
Each item is one speaker's continuous turn (which may contain multiple sentences).

Rules:
- Add natural sentence-ending punctuation (e.g. "।" for Hindi and Indic scripts that use danda, "." for English/Latin, "۔" for Urdu, plus "?" and "!") and clause punctuation (",") where the speaker naturally pauses or ends a sentence.
- For English or Latin words, use proper capitalization and fix broken contractions from speech recognition (e.g. "didn t" -> "didn't", "we ll" -> "we'll", "let s" -> "let's", "that s" -> "that's").
- Remove spoken disfluencies that hurt dubbing:
  1. Hesitation sounds ("uh", "um", "er", "ah", "hmm").
  2. Immediate stutters and accidental word or false-start repetitions (e.g. "what what do I mean" -> "what do I mean", "one uh one uh one one scale" -> "one scale", "why why is why am I" -> "why am I", "in both both of these" -> "in both of these", "it will capture it will learn" -> "it will learn").
  3. Discourse filler crutches and tag questions used as verbal tics — especially "right", "okay", "you know", "so basically" tacked onto the end or middle of clauses or sentences (e.g. "gives you Z1 to Z2 right" -> "gives you Z1 to Z2", "one more such block right" -> "one more such block.", "another set of parameters right" -> "another set of parameters."). Lecturers often say "right" after almost every sentence; DELETE every such filler/tag "right" completely (do NOT keep it as ", right?"). Keep "right" ONLY when it is a core noun/adjective/adverb of the sentence (e.g. "on the right side", "the right answer").
- Consecutive items with the same "speaker" are parts of one continuous turn, split at short pauses. If a sentence runs on into the next item from the same speaker, do NOT put a sentence-ending mark at the end of the first item; let it flow into the next item. Still add clause punctuation inside each item.
- NEVER paraphrase, translate, reorder, or change any substantive words, technical terms, symbols, or script.
- Return every input item with its id and cleaned, punctuated text.
Reply with JSON only: {{"items": [{{"id": <id>, "text": "<punctuated text>"}}]}}."""

PUNCT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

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


# Unicode script(s) each language is written in, as the first word of unicodedata.name(); Latin is always
# allowed too, since transcripts are often code-mixed with English words
SCRIPTS = {
    "as": ("BENGALI",),
    "bn": ("BENGALI",),
    "bhb": ("DEVANAGARI",),
    "bho": ("DEVANAGARI",),
    "brx": ("DEVANAGARI",),
    "doi": ("DEVANAGARI",),
    "en": (),
    "gu": ("GUJARATI",),
    "hi": ("DEVANAGARI",),
    "kn": ("KANNADA",),
    "ks": ("ARABIC", "DEVANAGARI"),
    "kok": ("DEVANAGARI",),
    "mai": ("DEVANAGARI",),
    "ml": ("MALAYALAM",),
    "mni": ("BENGALI", "MEETEI"),
    "mr": ("DEVANAGARI",),
    "ne": ("DEVANAGARI",),
    "or": ("ORIYA",),
    "pa": ("GURMUKHI",),
    "sa": ("DEVANAGARI",),
    "sat": ("OL", "DEVANAGARI"),
    "sd": ("ARABIC", "DEVANAGARI"),
    "ta": ("TAMIL",),
    "te": ("TELUGU",),
    "ur": ("ARABIC",),
}
JUNK_MIN_SCRIPT = 0.8  # below this share of letters in the language's script(s), a transcript is junk
JUNK_LOOP = re.compile(r"(.{1,10}?)\1{9,}", re.S)  # a 1-10 char unit repeated 10+ times in a row


def _junk_reason(text: str, language: str) -> str | None:
    """Why `text` looks like a degenerate ASR output (a repetition loop, or letters in the wrong script),
    or None when it looks like a real transcript."""
    if JUNK_LOOP.search(text):
        return "repetition loop"
    letters = [ch for ch in text if unicodedata.category(ch)[0] in "LM"]
    if not letters:
        return None
    allowed = ("LATIN",) + SCRIPTS.get(language, ())
    ok = sum(1 for ch in letters if unicodedata.name(ch, "").split(" ")[0] in allowed)
    if ok / len(letters) < JUNK_MIN_SCRIPT:
        return f"only {ok / len(letters):.0%} of letters in the {LANGUAGES.get(language, language)} script"
    return None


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


def merge_chunks(chunks: list[dict], max_gap: float = MERGE_MAX_GAP, joins: set[int] | None = None) -> list[dict]:
    """Rejoin consecutive same-speaker chunks less than `max_gap` seconds apart (the mini-pause cuts made to keep
    each ASR request short), or, given `joins` (ids of the chunks whose cut to the next is joined; cuts.check_cuts),
    exactly across those cuts. Returns new chunks with ids 0..M-1; each keeps its parts, as they are, in
    "sub_chunks". The merged text is made of the parts' texts; it counts as punctuated only if all of them are."""
    groups: list[list[dict]] = []
    for c in chunks:
        prev = groups[-1][-1] if groups else None
        if prev and prev["speaker"] == c["speaker"] and (
            prev["id"] in joins if joins is not None else c["start"] - prev["end"] < max_gap
        ):
            groups[-1].append(c)
        else:
            groups.append([c])

    merged = []
    for new_id, g in enumerate(groups):
        texts = [x["text"].strip() for x in g if x.get("text") and x["text"].strip()]
        errors = [x["error"] for x in g if x.get("error")]
        chunk = {
            "id": new_id,
            "speaker": g[0]["speaker"],
            "start": g[0]["start"],
            "end": g[-1]["end"],
            "cut_start": g[0]["cut_start"],
            "cut_end": g[-1]["cut_end"],
            "text": " ".join(texts) if texts else (None if errors else ""),
            "text_raw": " ".join(x.get("text_raw", x["text"]).strip() for x in g if x.get("text")),
            "punctuated": all(x.get("punctuated") for x in g if x.get("text")),
            "sub_chunks": [dict(x) for x in g],  # the short segments as they are: the UI shows them
        }
        if not texts and errors:
            chunk["error"] = "; ".join(errors)
        merged.append(chunk)
    return merged


class PunctWindowError(RuntimeError):
    """The reply was unusable in a way a smaller window may fix (too large, truncated, not JSON)."""


def punctuate_chunks(jdir: Path, chunks: list[dict], language: str, progress=None) -> dict:
    """Restore punctuation in each chunk's text via OpenRouter, PUNCT_WINDOW chunks per request, without changing
    any word. The text before is kept in chunk["text_raw"]; chunks done are marked "punctuated", so a retry only
    sends the rest. A chunk the model fails on keeps its unpunctuated text. `progress()` is called after each
    window. chunks.json is written at the end. Raises RuntimeError if there is no OpenRouter key."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip() or api_key("openrouter")
    todo = [c for c in chunks if c.get("text") and not c.get("punctuated")]
    stats = {"requests": 0, "attempts": 0, "failed": 0, "raw_dir": jdir / "punctuate_raw"}
    system = PUNCT_PROMPT.format(language=LANGUAGES.get(language, language))
    stats["raw_dir"].mkdir(exist_ok=True)
    try:
        for i in range(0, len(todo), PUNCT_WINDOW):
            _punctuate_window(todo[i : i + PUNCT_WINDOW], system, key, stats)
            if progress:
                progress()
    finally:
        (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    return stats


def _punctuate_window(window, system, key, stats):
    """Punctuate one window in a request; on PunctWindowError split it in half and retry each half."""
    items = [{"id": c["id"], "speaker": c["speaker"], "text": c["text"]} for c in window]
    try:
        content = _punct_request(
            [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(items, ensure_ascii=False, indent=1)}],
            key,
            stats,
        )
        out = _punct_parse(content)
    except PunctWindowError:
        if len(window) > 1:
            mid = len(window) // 2
            _punctuate_window(window[:mid], system, key, stats)
            _punctuate_window(window[mid:], system, key, stats)
        else:
            stats["failed"] += 1
        return
    except Exception:  # retries exhausted, or an error splitting won't fix: keep the unpunctuated text
        stats["failed"] += len(window)
        return
    for c in window:
        text = " ".join(str(out.get(c["id"]) or "").split())
        if text and _same_words(c["text"], text):
            c.setdefault("text_raw", c["text"])
            c["text"] = text
            c["punctuated"] = True
        else:
            stats["failed"] += 1


def _same_words(a: str, b: str) -> bool:
    """Whether `b` is a valid punctuated and disfluency-cleaned version of `a` (same words, minus fillers/stutters)."""
    def words(s):
        cleaned = "".join(ch.lower() if ch.isalnum() or unicodedata.category(ch).startswith("M") else " " for ch in s)
        return cleaned.split()

    wa, wb = words(a), words(b)
    if not wb or len(wb) > len(wa) + 2:
        return False
    if len(wa) > 6 and len(wb) < len(wa) * 0.5:
        return False
    aset = set(wa)
    return sum(1 for w in wb if w in aset) >= len(wb) * 0.85


def _punct_parse(content: str) -> dict[int, str]:
    """{id: text} from the reply. Raises PunctWindowError if it isn't the JSON asked for."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        data = json.loads(text)
    except ValueError:
        a, b = text.find("{"), text.rfind("}")  # some providers ignore response_format and add prose
        try:
            data = json.loads(text[a : b + 1]) if a != -1 and b > a else None
        except ValueError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise PunctWindowError(f"reply is not the expected JSON: {content[:200]}")
    return {i["id"]: i.get("text") for i in data["items"] if isinstance(i, dict) and isinstance(i.get("id"), int)}


def _punct_save_raw(stats, payload, res=None, error=None):
    """Write one attempt (request body + raw response) to punctuate_raw/<attempt>.json. No API key is stored."""
    stats["attempts"] += 1
    record = {
        "attempt": stats["attempts"],
        "time": datetime.now(timezone.utc).isoformat(),
        "url": OPENROUTER_URL,
        "request": payload,
    }
    if res is not None:
        record["status"] = res.status_code
        try:
            record["body"] = res.json()
        except ValueError:
            record["body"] = res.text
    else:
        record["error"] = error
    (stats["raw_dir"] / f"{stats['attempts']:04d}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))


def _punct_request(messages, key, stats) -> str:
    """POST one punctuation request. Returns the reply's text."""
    error = "unknown error"
    payload = {
        "model": PUNCT_MODEL,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": PUNCT_MAX_TOKENS,
        "response_format": {"type": "json_schema", "json_schema": {"name": "punctuation", "strict": True, "schema": PUNCT_SCHEMA}},
    }
    for attempt in range(RETRIES + 1):
        wait = min(BACKOFF * 2**attempt, MAX_WAIT)
        try:
            res = requests.post(
                OPENROUTER_URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=PUNCT_TIMEOUT
            )
        except requests.RequestException as exc:
            error = f"request failed: {exc}"
            _punct_save_raw(stats, payload, error=error)
        else:
            _punct_save_raw(stats, payload, res=res)
            stats["requests"] += 1
            try:
                body = res.json()
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}

            if res.status_code == 200 and body.get("choices"):
                choice = body["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise PunctWindowError("reply was cut off at the output limit")
                return (choice.get("message") or {}).get("content") or ""

            err = body.get("error") if isinstance(body.get("error"), dict) else {}
            error = f"OpenRouter {res.status_code}: {err.get('message') or res.text[:300]}"
            if res.status_code in (401, 402, 403):
                raise FatalASRError(error)
            if res.status_code == 413:
                raise PunctWindowError(error)
            if res.status_code != 429 and res.status_code < 500:
                raise RuntimeError(error)
            try:  # honour the server's Retry-After (seconds) when it sends one, up to RETRY_AFTER_MAX
                wait = max(min(float(res.headers.get("Retry-After", "")), RETRY_AFTER_MAX), wait)
            except ValueError:
                pass
        if attempt < RETRIES:
            time.sleep(wait)
    raise RuntimeError(error)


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
                text = res.json()["text"]
                junk = _junk_reason(text, language)
                if not junk:
                    return text
                error = f"junk transcript ({junk}): {text[:80]!r}"  # retried like a 5xx
            else:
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
