"""YouTube downloads for the studio (see pipeline_final.md). A link is downloaded first, into
storage/_youtube/<fetch_id>/, and played in the UI like an upload, so the user can pick the portion with the
real player. Creating a run from a fetch then moves the file into the run's folder.

Each fetch's state is saved as fetch.json next to its video, so a finished download survives a server restart.

Only youtube.com / youtu.be video links are accepted, and only the 11-character video id is kept from them;
the URL given to yt-dlp is rebuilt from it, so the server never fetches an address the user typed."""

import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlparse

MIN_HEIGHT = 144
MAX_HEIGHT = 720  # the highest resolution we download
MAX_SECONDS = 60 * 60  # longest video accepted
STALE_SECONDS = 24 * 3600  # a fetch nobody used is deleted after this
FETCH_ID = re.compile(r"^[0-9a-f]{32}$")
ACTIVE = ("checking", "downloading")

HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}
VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
PATH_ID = re.compile(r"^/(?:shorts|embed|v)/([A-Za-z0-9_-]{11})(?:/|$)")

# In-memory copies of the fetch records (fetch.json is the saved one). A record is replaced, never changed in
# place, like the studio's runs.
fetches: dict[str, dict] = {}
_lock = threading.Lock()
_root: Path | None = None


class Cancelled(Exception):
    """The user discarded the fetch while it was downloading."""


def configure(storage_dir: Path):
    global _root
    _root = storage_dir / "_youtube"
    _root.mkdir(exist_ok=True)


def video_url(url: str) -> str:
    """The canonical watch URL for a YouTube link. Raises ValueError for anything else."""
    parts = urlparse((url or "").strip())
    if parts.scheme not in ("http", "https") or (parts.hostname or "").lower() not in HOSTS:
        raise ValueError("that isn't a YouTube link")
    host = parts.hostname.lower()
    if host.endswith("youtu.be"):
        video_id = parts.path.strip("/").split("/")[0]
    elif parts.path == "/watch":
        video_id = (parse_qs(parts.query).get("v") or [""])[0]
    else:
        m = PATH_ID.match(parts.path)
        video_id = m.group(1) if m else ""
    if not VIDEO_ID.match(video_id):
        raise ValueError("couldn't find a video in that link")
    return f"https://www.youtube.com/watch?v={video_id}"


def _dir(fetch_id: str) -> Path:
    return _root / fetch_id


def _set(fetch_id: str, /, persist: bool = True, **fields):
    """Update the record and, unless it's only a progress tick, save it to fetch.json."""
    with _lock:
        rec = {**fetches.get(fetch_id, {}), **fields}
        fetches[fetch_id] = rec
        if persist and _dir(fetch_id).is_dir():
            tmp = _dir(fetch_id) / "fetch.json.tmp"
            tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
            tmp.replace(_dir(fetch_id) / "fetch.json")


def _forget(fetch_id: str):
    """Delete the fetch's folder and record."""
    shutil.rmtree(_dir(fetch_id), ignore_errors=True)
    with _lock:
        fetches.pop(fetch_id, None)


def _wipe_files(fetch_id: str):
    """Delete what a failed download left, keeping fetch.json so the error can still be read."""
    for p in _dir(fetch_id).iterdir():
        if p.name != "fetch.json":
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


def start(url: str, height: int, ffmpeg_bin: str) -> dict:
    """Check the link, then fetch the video in the background. Returns the record to poll. ValueError for a
    bad link or resolution."""
    link = video_url(url)
    if not MIN_HEIGHT <= height <= MAX_HEIGHT:
        raise ValueError(f"resolution must be between {MIN_HEIGHT}p and {MAX_HEIGHT}p")
    _delete_stale()

    fetch_id = uuid.uuid4().hex
    _dir(fetch_id).mkdir()
    _set(fetch_id, fetch_id=fetch_id, url=link, height=height, status="checking", title=None, duration=None,
         percent=0, error=None, created=time.time())
    threading.Thread(target=_fetch, args=(fetch_id, link, height, ffmpeg_bin), daemon=True).start()
    return fetches[fetch_id]


def _fetch(fetch_id: str, link: str, height: int, ffmpeg_bin: str):
    try:
        try:
            import yt_dlp
        except ImportError:
            raise RuntimeError("yt-dlp isn't installed on the server (pip install yt-dlp)")

        streams = {"n": 1, "done": 0}

        def hook(d):
            if fetches.get(fetch_id, {}).get("status") == "discarded":
                raise Cancelled()
            # video and audio come as separate downloads, each counted from 0 to 100
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            frac = 0.0
            if d["status"] == "finished":
                streams["done"] += 1
            elif total:
                frac = (d.get("downloaded_bytes") or 0) / total
            _set(fetch_id, persist=False, percent=round(100 * min((streams["done"] + frac) / streams["n"], 1.0), 1))

        opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": f"bv*[height<={height}]+ba/b[height<={height}]",
            "merge_output_format": "mp4",
            "outtmpl": str(_dir(fetch_id) / "video.%(ext)s"),
            "ffmpeg_location": ffmpeg_bin,
            "progress_hooks": [hook],
            "socket_timeout": 30,
            "retries": 3,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(link, download=False)
            if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                raise RuntimeError("live streams can't be downloaded")
            duration = info.get("duration")
            if not duration:
                raise RuntimeError("couldn't read the video's length")
            if duration > MAX_SECONDS:
                raise RuntimeError(f"the video is {duration / 60:.0f} min long; the limit is {MAX_SECONDS // 60} min")
            streams["n"] = len(info.get("requested_formats") or [1])
            _set(fetch_id, status="downloading", title=info.get("title") or "YouTube video", duration=duration,
                 height_got=info.get("height"))
            ydl.download([link])

        files = [p for p in _dir(fetch_id).glob("video.*") if p.suffix == ".mp4"]
        if not files:
            raise RuntimeError("the download produced no video file")
        _set(fetch_id, status="ready", percent=100, filename=files[0].name)
    except Cancelled:
        _forget(fetch_id)
    except Exception as exc:
        if _dir(fetch_id).is_dir():
            _wipe_files(fetch_id)
        _set(fetch_id, status="error", error=_clean(exc))


def _clean(exc: Exception) -> str:
    """yt-dlp errors start with 'ERROR: ' and may carry ANSI colour codes."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).strip()
    return text[len("ERROR: "):] if text.startswith("ERROR: ") else text


def get(fetch_id: str) -> dict | None:
    """A fetch's record: from memory, else loaded from its fetch.json (after a server restart). One that was
    still downloading when the server stopped comes back as an error."""
    if not FETCH_ID.match(fetch_id):
        return None
    if fetch_id in fetches:
        return fetches[fetch_id]
    path = _dir(fetch_id) / "fetch.json"
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text())
    except ValueError:
        return None
    with _lock:
        fetches[fetch_id] = rec
    if rec.get("status") == "discarded":
        _forget(fetch_id)
        return None
    if rec.get("status") in ACTIVE:
        _wipe_files(fetch_id)
        _set(fetch_id, status="error", error="the download was interrupted by a server restart; start it again")
    return fetches[fetch_id]


def video_path(fetch_id: str) -> Path | None:
    rec = get(fetch_id)
    if not rec or rec.get("status") != "ready":
        return None
    path = _dir(fetch_id) / rec["filename"]
    return path if path.exists() else None


def take(fetch_id: str, dest: Path) -> dict:
    """Move a finished fetch's video to `dest` (a path with the .mp4 suffix) and forget the fetch. Returns its
    record. KeyError if there's no such fetch, ValueError if it isn't finished."""
    rec = get(fetch_id)
    if rec is None:
        raise KeyError(fetch_id)
    path = video_path(fetch_id)
    if path is None:
        raise ValueError("the video isn't downloaded (yet)")
    shutil.move(str(path), str(dest))
    _forget(fetch_id)
    return rec


def discard(fetch_id: str) -> bool:
    """Drop a fetch the user doesn't want. One still downloading is stopped by its progress hook."""
    rec = get(fetch_id)
    if rec is None:
        return False
    if rec["status"] in ACTIVE:
        _set(fetch_id, status="discarded")
    else:
        _forget(fetch_id)
    return True


def _delete_stale():
    """Delete fetches nobody used for STALE_SECONDS (by their folder's age), except ones still downloading."""
    cutoff = time.time() - STALE_SECONDS
    for d in _root.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff and fetches.get(d.name, {}).get("status") not in ACTIVE:
            _forget(d.name)
