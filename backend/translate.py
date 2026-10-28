import json
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import requests

try:
    from .asr import BACKOFF, MAX_WAIT, RETRIES, RETRY_AFTER_MAX, api_key
except ImportError:
    from asr import BACKOFF, MAX_WAIT, RETRIES, RETRY_AFTER_MAX, api_key

# Chat-completions transport. The docs also describe POST /translate, but the live
# gateway returns 404 for it; this route is the one the console quickstart uses.
API_URL = "https://api.bodhan.ai/v1/chat/completions"
MODEL = "indic-translate"
TARGET_SCRIPT = "codemix"  # native script, with common English words kept in English; not offered for "en"
TIMEOUT = 120  # seconds per request; a full batch takes longer than one ASR chunk

# The gateway allows about 16 requests per 60 s for this model (the 17th in a burst gets a 429 with
# Retry-After), whatever the per-key headers say. Stay under it: at most RATE_LIMIT sends per RATE_WINDOW.
RATE_LIMIT = 15
RATE_WINDOW = 61  # seconds; the real window is 60, plus a second of margin
_sent = deque()  # monotonic times of recent sends, shared by every job
_sent_lock = threading.Lock()

# Batching: several chunks per request saves rate limit and gives the model context.
# The context window is 32K tokens for input + output. 4000 characters stays far below
# it even for Indic scripts, which take more tokens per character than English.
MAX_BATCH_CHARS = 700
MAX_BATCH_CHUNKS = 30
MARKER = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")

# Target languages accepted by the Bodhan translation API (bhb and bho are refused)
LANGUAGES = {
    "as": "Assamese",
    "bn": "Bengali",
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


class FatalTranslationError(RuntimeError):
    """An error every request would hit (bad key, unsupported language), so the whole job stops."""


class BatchError(RuntimeError):
    """The batch failed in a way a smaller batch may fix (too large, truncated, markers lost)."""


def translate_chunks(
    jdir: Path, chunks: list[dict], source: str, target: str, progress=None, only: set[int] | None = None
) -> dict:
    """Fill chunk["translation"] for every chunk with text and no translation yet (or a failed one); chunks
    already translated are kept, so a retry only sends the rest. The caller clears translations made for
    another target. Returns request stats. `progress()` is called after each batch, so the caller can
    publish translations as they arrive. `only`: chunk ids, to translate just those (an edited segment).
    chunks.json is written even when a fatal error stops the run."""
    todo = [
        c for c in chunks
        if c.get("text") and c.get("translation") is None and (only is None or c["id"] in only)
    ]
    for c in todo:
        c.pop("translation_error", None)
    stats = {"requests": 0, "rate_limits": {}, "attempts": 0, "raw_dir": jdir / "translation_raw"}

    try:
        if source == target:
            for c in todo:
                c["translation"] = c["text"]
        else:
            stats["raw_dir"].mkdir(exist_ok=True)
            key = api_key("translate")
            langs = {"target_language_code": target}
            if target != "en":  # the API rejects codemix for English
                langs["target_script"] = TARGET_SCRIPT
            if source in LANGUAGES:  # bhb / bho can be transcribed but aren't translation codes
                langs["source_language_code"] = source
            for batch in _batches(todo):
                _translate_batch(batch, langs, key, stats)
                if progress:
                    progress()
    finally:
        for c in chunks:
            c.setdefault("translation", None)
        (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    stats["failed"] = sum(1 for c in chunks if c.get("translation_error"))
    return stats


def _batches(chunks):
    """Consecutive chunks packed up to MAX_BATCH_CHARS / MAX_BATCH_CHUNKS."""
    batch, size = [], 0
    for c in chunks:
        n = len(c["text"])
        if batch and (size + n > MAX_BATCH_CHARS or len(batch) >= MAX_BATCH_CHUNKS):
            yield batch
            batch, size = [], 0
        batch.append(c)
        size += n
    if batch:
        yield batch


def _translate_batch(batch, langs, key, stats):
    """Translate a batch in one request; on BatchError split it in half and retry each half."""
    if len(batch) == 1:
        text = _one_line(batch[0]["text"])
    else:
        text = "\n\n".join(f"[{i}] {_one_line(c['text'])}" for i, c in enumerate(batch, 1))

    try:
        out, truncated = _request(text, langs, key, stats)
        if truncated:
            raise BatchError("translation was truncated")
        parts = [out.strip()] if len(batch) == 1 else _parse(out, len(batch))
    except FatalTranslationError:
        raise
    except BatchError as exc:
        if len(batch) == 1:
            batch[0]["translation_error"] = str(exc)
            return
        mid = len(batch) // 2
        _translate_batch(batch[:mid], langs, key, stats)
        _translate_batch(batch[mid:], langs, key, stats)
        return
    except Exception as exc:  # retries exhausted or a request error splitting won't fix
        for c in batch:
            c["translation_error"] = str(exc)
        return

    for c, part in zip(batch, parts):
        c["translation"] = part


def _one_line(text):
    return " ".join(text.split())


def _parse(out, n):
    """Map "[i] ..." lines back to n chunks. Raises BatchError unless every marker 1..n appears once."""
    parts: dict[int, list[str]] = {}
    current = None
    for line in out.splitlines():
        m = MARKER.match(line)
        if m:
            current = int(m.group(1))
            if current in parts:
                raise BatchError(f"marker [{current}] repeated in translation")
            parts[current] = [m.group(2).strip()]
        elif line.strip():
            if current is None:
                raise BatchError("text before the first marker in translation")
            parts[current].append(line.strip())
    if sorted(parts) != list(range(1, n + 1)):
        raise BatchError(f"expected markers 1..{n}, got {sorted(parts)}")
    return [" ".join(parts[i]).strip() for i in range(1, n + 1)]


def _save_raw(stats, payload, res=None, error=None):
    """Write one attempt (request body + raw response) to translation_raw/<attempt>.json. No API key is stored."""
    stats["attempts"] += 1
    record = {
        "attempt": stats["attempts"],
        "time": datetime.now(timezone.utc).isoformat(),
        "url": API_URL,
        "request": payload,
    }
    if res is not None:
        record["status"] = res.status_code
        record["headers"] = dict(res.headers)
        try:
            record["body"] = res.json()
        except ValueError:
            record["body"] = res.text
    else:
        record["error"] = error
    path = stats["raw_dir"] / f"{stats['attempts']:04d}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))


def _throttle():
    """Block until another request fits in the rate window, then count it. Retries count too."""
    with _sent_lock:
        while True:
            now = time.monotonic()
            while _sent and now - _sent[0] >= RATE_WINDOW:
                _sent.popleft()
            if len(_sent) < RATE_LIMIT:
                _sent.append(now)
                return
            time.sleep(_sent[0] + RATE_WINDOW - now)


def _request(text, langs, key, stats):
    """POST one translation. Returns (translation, truncated)."""
    error = "unknown error"
    payload = {"model": MODEL, "messages": [{"role": "user", "content": text}], **langs}
    for attempt in range(RETRIES + 1):
        wait = min(BACKOFF * 2**attempt, MAX_WAIT)
        _throttle()
        try:
            res = requests.post(
                API_URL,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
                timeout=TIMEOUT,
            )
        except requests.RequestException as exc:
            error = f"request failed: {exc}"
            _save_raw(stats, payload, error=error)
        else:
            _save_raw(stats, payload, res=res)
            stats["requests"] += 1
            for h in ("X-Ratelimit-Api_key-Limit-Requests", "X-Ratelimit-Api_key-Limit-Max_parallel_requests"):
                if h in res.headers:
                    stats["rate_limits"][h] = res.headers[h]

            try:
                body = res.json()
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}

            if res.status_code == 200 and body.get("choices"):
                choice = body["choices"][0]
                truncated = bool(body.get("truncated")) or choice.get("finish_reason") == "length"
                return choice["message"]["content"], truncated

            err = body.get("error") if isinstance(body.get("error"), dict) else {}
            code = err.get("code", "")
            message = err.get("message") or body.get("detail") or res.text[:300]
            error = f"Bodhan translate {res.status_code} {code}: {message}"
            if res.status_code == 401 or code == "unsupported_language":
                raise FatalTranslationError(error)
            if res.status_code == 413:
                raise BatchError(error)
            if res.status_code != 429 and res.status_code < 500:
                raise RuntimeError(error)
            try:  # honour the server's Retry-After (seconds) when it sends one, up to RETRY_AFTER_MAX
                wait = max(min(float(res.headers.get("Retry-After", "")), RETRY_AFTER_MAX), wait)
            except ValueError:
                pass
        if attempt < RETRIES:
            time.sleep(wait)
    raise RuntimeError(error)
