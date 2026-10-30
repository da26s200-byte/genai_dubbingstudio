"""Pause-split preview: a small app beside the studio, for trying a different chunking.

The studio's preprocessing (trim, Mel-Band RoFormer separation, Nemotron diarization, faces/Light-ASD fixes,
speaker gender), or a studio run's results reused as they are; then:
1. every speaker turn is cut at each silence of at least SPLIT_PAUSE_S (and, past the ASR's 15 s, as the studio
   does), and each piece is transcribed (Bodhan);
2. Gemma (BOUNDARY_MODEL) reads the transcripts in order and judges every cut: kept, unless translating the two sides
   into the target language separately would hurt the translation; then the pieces are merged into one box;
3. the boxes are punctuated, machine translated (Bodhan) and checked (review.py, Gemini flash-lite);
4. each box's translation is read aloud (tts.py: Bodhan, text over 200 characters split, at punctuation where it
   can be, and the clips joined) and each box's clip is fitted on its own with the studio's cadence (pauses
   matched to the original speaker's by speech progress), matched in loudness to the original speaker, at most
   MAX_SPEED, and placed at the box's start, then mixed with the background into dubbed.mp4
   (dubbing.py's mix). Refit (POST /api/runs/{id}/refit) redoes only this fit from the clips there are.
The UI (index.html) shows the boxes under the video with the pauses between them.

Reuses backend/ (main.py's trim / extract / separate, diarization.py, asr.py, translate.py, review.py, tts.py,
dubbing.py's mixing) without changing it. Runs live in storage/pause_runs/<id>/, apart from the studio's.
Start with run_pause_app.sh (port 8010)."""

import json
import math
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend import asr, diarization, dubbing, review, translate, tts
from backend import main as backend_main  # loads nothing heavy: the separator is loaded on first use

ROOT = Path(__file__).resolve().parent.parent
STUDIO_DIR = backend_main.STORAGE_DIR
STORAGE_DIR = STUDIO_DIR / "pause_runs"
STORAGE_DIR.mkdir(exist_ok=True)
LIPSYNC = ROOT / "lipsync"
RUN_ID = re.compile(r"^[0-9a-f]{32}$")

SPLIT_PAUSE_S = 0.5  # a silence at least this long inside a speaker's turn cuts it
MIN_PIECE_S = 0.2  # pieces of speech shorter than this between cuts are dropped (clicks, breaths)
ASR_RETRY_DELAY_S = 180  # a piece whose ASR failed is tried once more, this long after it failed, once all are done
MAX_SPEED = 1.65  # the stitch speeds no clip up beyond this; what still doesn't fit runs past its box
SPEED_FLOOR = 1.1  # if any box needs more than SPEED_FLOOR_FROM, every box is sped up to at least this ...
SPEED_FLOOR_FROM = 1.35  # ... (its pauses are then stretched to fill what it no longer needs)

BOUNDARY_MODEL = "google/gemma-4-26b-a4b-it"  # Gemma 4 MoE (26B, 4B active)
BOUNDARY_WINDOW = 40  # pieces per request ...
BOUNDARY_CONTEXT = 3  # ... plus this many read-only neighbours on each side
BOUNDARY_TIMEOUT = 180
BOUNDARY_REASONING = {"enabled": False}  # off: Gemma thinking at any effort (or budget) second-guesses until it runs out of tokens; the reason in the reply comes before the verdict instead
BOUNDARY_MAX_TOKENS = 16000  # reasoning tokens count toward this too
BOUNDARY_PROMPT = """You prepare a speech transcript in {source} for machine translation into {target}. The audio was \
cut at every silence of at least {pause} s (or, where "forced" is true, because it was too long for speech \
recognition), and each piece will be translated ON ITS OWN. Pieces are kept apart wherever possible, so the dub \
can pause where the speaker paused; two pieces are joined only if translating them separately would hurt the \
translation. The transcripts have no punctuation yet, so a missing full stop means nothing.

"pieces" are the pieces in order. Judge EVERY cut listed in "cuts": a cut is between piece "after" and the next \
piece by the same speaker; "joined" is the end of the one and the start of the next, with "|" at the cut.

For each cut, ask: if the left side and the right side are each translated into {target} on their own, will both \
come out grammatical, with the same meaning, and with the words in the same order as translating them together?
- "keep" if yes. Typically: the cut is between two sentences, or between two clauses that each have their own \
subject and verb, even when the right side starts with a conjunction ("and", "but", "so", "when", "because", \
"और", "लेकिन", "क्योंकि", "जब") or the left side ends with one; or the cut is after a discourse word ("so", \
"okay", "now").
- "join" if no. Typically: one side has no verb of its own; a verb is cut from its object or complement; a \
preposition or postposition from its noun; a subject from its verb; an auxiliary or modal from its main verb \
("have to | decide", "करने | की कोशिश"); a relative or complement clause from the word it belongs to; a fixed \
pair is split ("instead of X | Y", "not only | but also", "between A | and B"); or a name, number or list is split. \
Also "join" whenever {target} would have to move a word across the cut to say it naturally: in verb-final \
languages (most Indic languages) the verb, auxiliaries and postpositions go at the end of the clause, and \
relative and adverbial clauses go before what they modify, so a clause split anywhere but at its edge must be \
joined.

Examples ("joined" -> verdict: reason), with the {target} problem they avoid shown for Hindi:
- "we trained the model on this data | and then it learned the function" -> keep: two clauses, each with its own \
subject and verb; "and" only starts the second.
- "we tried the bigger network and | the results did not improve" -> keep: "and" ends a complete clause and a new \
clause starts; nothing moves.
- "when you add more layers | the training gets slower" -> keep: the "when" clause is complete ("जब आप और layers \
जोड़ते हैं" | "तो training धीमी हो जाती है"), the order stays.
- "this is why the loss goes down | now let us look at the gradient" -> keep: two sentences.
- "right | so let us start with vectors" -> keep: a discourse word, then a new sentence.
- "मैंने model को train किया | और फिर उसने pattern सीख लिया" -> keep: two clauses, each with its own verb.
- "the model fails in cases where | the training data has no labels" -> join: "where" opens a relative clause that \
continues on the right; alone, the left ends on a dangling "जहाँ".
- "most engineers, instead of deriving the formula, | decided to look it up" -> join: the subject is on the left and \
its verb on the right; alone, "decided to look it up" has no subject.
- "we minimise the loss using | gradient descent" -> join: "using" is cut from its object, and the verb must come \
last ("gradient descent का इस्तेमाल करके loss को कम करते हैं").
- "you will need to | retrain the model" -> join: a modal cut from its main verb ("model को फिर से train करना \
पड़ेगा" is one verb group).
- "this result is important for | understanding why the model fails" -> join: the complement must move before \
"important" ("model क्यों fail होता है यह समझने के लिए यह result ज़रूरी है").
- "the first convolutional | layer of the network" -> join: a noun phrase is split.
- "हम इस data को | अलग-अलग groups में बाँटने की कोशिश करते हैं" -> join: the object is cut from its verb.

Give the reason first, naming the word or phrase that would be stranded or moved (or the two clauses for \
"keep"), then the verdict. Return every cut exactly once.
Reply with JSON only: {{"cuts": [{{"after": <id>, "reason": "<why>", "verdict": "keep" | "join"}}]}}."""

JOIN_WORDS = 8  # words from each side of a cut shown in "joined"

# Statuses while the pipeline runs; a run in one of these can't be started again
RUNNING = {
    "queued", "trimming", "extracting_audio", "separating", "diarizing", "faces", "splitting", "transcribing",
    "asr_retry_wait", "retrying_asr", "checking_cuts", "punctuating", "translating", "reviewing", "synthesizing",
    "stitching",
}

app = FastAPI()
runs: dict[str, dict] = {}  # in memory while the app is up; state.json on disk
_lock = threading.Lock()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _run_dir(run_id: str) -> Path:
    if not RUN_ID.match(run_id):
        raise HTTPException(status_code=404, detail="no run with this id")
    return STORAGE_DIR / run_id


def _save(jdir: Path, state: dict):
    (jdir / "state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False))


def _set(run_id: str, /, save: bool = False, **fields):
    """Update a run's state (a new dict, so a request can serialise the old one); `save` also writes it."""
    with _lock:
        state = {**runs.get(run_id, {}), **fields}
        runs[run_id] = state
    if save:
        _save(STORAGE_DIR / run_id, state)


def _load(run_id: str) -> dict:
    if run_id not in runs:
        path = _run_dir(run_id) / "state.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="no run with this id")
        state = json.loads(path.read_text())
        if state.get("status") in RUNNING:  # the app stopped while it ran
            state.update(status="error", error="interrupted: the app was restarted while this run was in progress")
        runs[run_id] = state
    return runs[run_id]


# --- endpoints ---


@app.get("/api/languages")
def languages():
    return {"source": asr.LANGUAGES, "target": translate.LANGUAGES}


@app.get("/api/studio-runs")
def studio_runs():
    """Studio runs whose preprocessing (vocals_16k.wav, diarization.json, the video) can be reused, newest
    first."""
    out = []
    for d in STUDIO_DIR.iterdir():
        if not (RUN_ID.match(d.name) and (d / "run.json").exists()):
            continue
        if not ((d / "vocals_16k.wav").exists() and (d / "diarization.json").exists()):
            continue
        info = json.loads((d / "run.json").read_text())
        if info.get("video") and (d / info["video"]).exists():
            out.append({
                "run_id": d.name,
                "name": info.get("name"),
                "created": info.get("created"),
                "language": info.get("language"),
                "range": info.get("range"),
                "num_speakers": info.get("num_speakers"),
            })
    return sorted(out, key=lambda r: r["created"] or "", reverse=True)


@app.get("/api/runs")
def list_runs():
    out = []
    for d in STORAGE_DIR.iterdir():
        if RUN_ID.match(d.name) and (d / "state.json").exists():
            s = _load(d.name)
            out.append({k: s.get(k) for k in ("run_id", "name", "created", "language", "target_language", "status")})
    return sorted(out, key=lambda r: r["created"] or "", reverse=True)


@app.post("/api/runs")
async def create_run(
    file: UploadFile | None = File(None),
    studio_run: str | None = Form(None),
    language: str = Form(...),
    target_language: str = Form(...),
    range_start: float | None = Form(None),
    range_end: float | None = Form(None),
):
    """Start a run from an uploaded video (optionally only range_start..range_end, seconds) or from a studio run's
    preprocessing (`studio_run`, its id; nothing in it is changed). The whole pipeline runs in the background;
    poll GET /api/runs/{id}."""
    if (file is None) == (studio_run is None):
        raise HTTPException(status_code=400, detail="send either a file or a studio_run")
    if language not in asr.LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported language: {language}")
    if target_language not in translate.LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported target language: {target_language}")
    try:  # fail now rather than after separation
        asr.api_key("asr")
        asr.api_key("translate")
        asr.api_key("tts")
        review.api_key()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    portion = None
    if file is not None and (range_start is not None or range_end is not None):
        start = max(range_start or 0.0, 0.0)
        if range_end is not None and range_end <= start:
            raise HTTPException(status_code=400, detail="the portion's end must be after its start")
        portion = [round(start, 3), None if range_end is None else round(range_end, 3)]

    run_id = uuid.uuid4().hex
    jdir = STORAGE_DIR / run_id
    jdir.mkdir(parents=True)
    if studio_run is not None:
        src = STUDIO_DIR / studio_run
        if not (RUN_ID.match(studio_run) and (src / "run.json").exists()):
            shutil.rmtree(jdir)
            raise HTTPException(status_code=404, detail="no studio run with this id")
        name = json.loads((src / "run.json").read_text()).get("name") or studio_run[:8]
        upload_path = None
    else:
        name = file.filename or "video"
        upload_path = jdir / f"{'original' if portion else 'input'}{Path(file.filename or '').suffix or '.mp4'}"
        with upload_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

    state = {
        "run_id": run_id,
        "name": name,
        "created": _now(),
        "language": language,
        "target_language": target_language,
        "studio_run": studio_run,
        "range": portion,
        "split_pause_s": SPLIT_PAUSE_S,
        "status": "queued",
        "error": None,
        "video": None,
        "pieces": [],
        "boxes": [],
        "timings": {},
    }
    _set(run_id, save=True, **state)
    threading.Thread(target=_pipeline, args=(run_id, jdir, upload_path), daemon=True).start()
    return runs[run_id]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return _load(run_id)


@app.get("/api/runs/{run_id}/video")
def get_video(run_id: str):
    state = _load(run_id)
    if not state.get("video"):
        raise HTTPException(status_code=404, detail="no video yet")
    return FileResponse(_run_dir(run_id) / state["video"], media_type="video/mp4")


@app.get("/api/runs/{run_id}/dubbed")
def get_dubbed(run_id: str):
    path = _run_dir(run_id) / "dubbed.mp4"
    if not (_load(run_id).get("dub") and path.exists()):
        raise HTTPException(status_code=404, detail="not dubbed yet")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/runs/{run_id}/tts/{box_id}")
def get_tts(run_id: str, box_id: int):
    path = _run_dir(run_id) / "tts" / f"{box_id:04d}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no clip for this box")
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/runs/{run_id}/dub")
def redub(run_id: str):
    """Read the boxes of a finished run aloud and stitch them again (a run from before TTS, or one whose dub
    failed). Clips already made from the same text with the same voice are kept."""
    state = _load(run_id)
    jdir = _run_dir(run_id)
    if state.get("status") in RUNNING:
        raise HTTPException(status_code=409, detail="the run is still in progress")
    if not (jdir / "chunks.json").exists():
        raise HTTPException(status_code=409, detail="the run has no translated boxes")
    try:
        asr.api_key("tts")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    boxes = json.loads((jdir / "chunks.json").read_text())
    _set(run_id, status="synthesizing", error=None, save=True)
    threading.Thread(target=_pipeline, args=(run_id, jdir, None, boxes), daemon=True).start()
    return runs[run_id]


@app.post("/api/runs/{run_id}/refit")
def refit(run_id: str):
    """Fit and stitch a finished run's clips again (no TTS requests)."""
    state = _load(run_id)
    jdir = _run_dir(run_id)
    if state.get("status") in RUNNING:
        raise HTTPException(status_code=409, detail="the run is still in progress")
    if not (jdir / "chunks.json").exists():
        raise HTTPException(status_code=409, detail="the run has no translated boxes")
    boxes = json.loads((jdir / "chunks.json").read_text())
    if not any(b.get("tts_file") for b in boxes):
        raise HTTPException(status_code=409, detail="the run has no TTS clips yet")
    _set(run_id, status="stitching", error=None, save=True)
    threading.Thread(target=_pipeline, args=(run_id, jdir, None, boxes, True), daemon=True).start()
    return runs[run_id]


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str):
    state = _load(run_id)
    if state.get("status") in RUNNING:
        raise HTTPException(status_code=409, detail="the run is still in progress")
    shutil.rmtree(_run_dir(run_id), ignore_errors=True)
    runs.pop(run_id, None)
    return {"run_id": run_id, "deleted": True}


@app.get("/")
def index():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


# --- the pipeline ---


def _pipeline(run_id: str, jdir: Path, upload_path: Path | None, boxes: list[dict] | None = None, refit: bool = False):
    """The whole run, or (`boxes`, from chunks.json) only its dub, or (`refit`) only the fit and stitch."""
    try:
        if boxes is None:
            _steps(run_id, jdir, upload_path)
        elif refit:
            _stitch(run_id, jdir, boxes)
        else:
            _dub(run_id, jdir, boxes)
    except Exception as exc:
        _set(run_id, save=True, status="error", error=f"{runs[run_id].get('status')}: {exc}")


def _timed(run_id: str, name: str, start: float):
    _set(run_id, timings={**runs[run_id]["timings"], name: round(time.perf_counter() - start, 2)})


def _steps(run_id: str, jdir: Path, upload_path: Path | None):
    state = runs[run_id]
    language, target = state["language"], state["target_language"]

    # 1. the studio's preprocessing, or a studio run's results
    if state["studio_run"]:
        turns, video = _reuse(jdir, STUDIO_DIR / state["studio_run"])
        _set(run_id, video=video, save=True)
    else:
        video_path = upload_path
        if state["range"]:
            _set(run_id, status="trimming")
            video_path = jdir / "input.mp4"
            backend_main._trim(upload_path, video_path, *state["range"])
        _set(run_id, status="extracting_audio", video=video_path.name, save=True)
        audio_path = backend_main.extract_audio(video_path, jdir)
        _set(run_id, status="separating")
        t = time.perf_counter()
        vocals_path = backend_main.separate(audio_path, jdir)
        _timed(run_id, "separation", t)
        _set(run_id, status="diarizing")
        t = time.perf_counter()
        turns = diarization.diarize_vocals(jdir, vocals_path, backend_main.FFMPEG_BIN)
        _set(run_id, status="faces")
        turns = _faces(jdir, video_path, turns)
        _timed(run_id, "diarization", t)
    payload = json.loads((jdir / "diarization.json").read_text())
    _set(run_id, num_speakers=payload["num_speakers"], genders=payload.get("genders") or {},
         asd=(payload.get("asd") or {}).get("applied"))

    # 2. cut at pauses, transcribe each piece
    _set(run_id, status="splitting")
    pieces = split_pieces(jdir, turns)
    _set(run_id, pieces=_view(pieces), asr_done=0, asr_total=len(pieces), save=True)
    _set(run_id, status="transcribing")
    t = time.perf_counter()

    def report():
        _set(run_id, pieces=_view(pieces), asr_done=sum(1 for p in pieces if p.get("text") is not None or p.get("error")))

    transcribe(jdir, pieces, language, progress=report)
    failed = [p for p in pieces if p.get("error")]
    if failed:  # one more try each, ASR_RETRY_DELAY_S after it failed
        retry_at = max(p["failed_at"] for p in failed) + ASR_RETRY_DELAY_S
        _set(run_id, status="asr_retry_wait", asr_retry_at=datetime.fromtimestamp(retry_at).isoformat(timespec="seconds"),
             asr_failed=len(failed), save=True)
        for p in sorted(failed, key=lambda p: p["failed_at"]):
            time.sleep(max(p["failed_at"] + ASR_RETRY_DELAY_S - time.time(), 0))
            _set(run_id, status="retrying_asr")
            transcribe(jdir, [p], language, progress=report)
        _set(run_id, asr_retry_at=None, asr_failed=sum(1 for p in pieces if p.get("error")))
    (jdir / "pieces.json").write_text(json.dumps(pieces, indent=2, ensure_ascii=False))
    _timed(run_id, "asr", t)
    _set(run_id, pieces=_view(pieces), save=True)

    # 3. the cuts where the speaker didn't stop, then the boxes
    _set(run_id, status="checking_cuts")
    t = time.perf_counter()
    merges, cut_stats = check_cuts(jdir, pieces, language, target)
    boxes = merge_boxes(pieces, merges)
    (jdir / "pieces.json").write_text(json.dumps(pieces, indent=2, ensure_ascii=False))
    _timed(run_id, "cut_check", t)
    _set(run_id, pieces=_view(pieces), boxes=_view(boxes), cut_check=cut_stats, save=True)

    # 4. punctuation, translation, the translation check (each writes chunks.json: the boxes)
    _set(run_id, status="punctuating")
    t = time.perf_counter()
    try:
        asr.punctuate_chunks(jdir, boxes, language)
    except Exception:  # the boxes keep their unpunctuated text
        pass
    _timed(run_id, "punctuation", t)
    _set(run_id, boxes=_view(boxes), status="translating")
    t = time.perf_counter()
    stats = translate.translate_chunks(jdir, boxes, language, target, progress=lambda: _set(run_id, boxes=_view(boxes)))
    _timed(run_id, "translation", t)
    _set(run_id, boxes=_view(boxes), translation_failed=stats["failed"], save=True)
    if target != language:
        _set(run_id, status="reviewing")
        t = time.perf_counter()
        try:
            rstats = review.review_chunks(jdir, boxes, language, target, progress=lambda: _set(run_id, boxes=_view(boxes)))
        except Exception as exc:  # the translations stay as they are
            rstats = {"model": review.MODEL, "error": str(exc)}
        _timed(run_id, "review", t)
        _set(run_id, review=rstats)
    _set(run_id, boxes=_view(boxes), save=True)
    _dub(run_id, jdir, boxes)


def _dub(run_id: str, jdir: Path, boxes: list[dict]):
    """5. TTS for every box (reusing clips made from the same text and voice), then the vanilla fit."""
    state = runs[run_id]
    if state.get("studio_run"):  # runs from before TTS reused only vocals_16k.wav
        _link_stems(jdir, STUDIO_DIR / state["studio_run"])
    _set(run_id, status="synthesizing")
    t = time.perf_counter()

    def report():
        _set(run_id, boxes=_view(boxes), tts_done=sum(1 for b in boxes if b.get("tts_file") or b.get("tts_error")),
             tts_total=sum(1 for b in boxes if b.get("translation")))

    tstats = tts.synthesize_chunks(jdir, boxes, state["target_language"], progress=report, reuse=True)
    for b in boxes:
        b["tts_pieces"] = len(tts._split(b["translation"])) if b.get("translation") else None
    _timed(run_id, "tts", t)
    _set(run_id, boxes=_view(boxes), voices=tstats["voices"], tts_failed=tstats["failed"], save=True)
    _stitch(run_id, jdir, boxes)


def _stitch(run_id: str, jdir: Path, boxes: list[dict]):
    """6. The vanilla fit and the mix."""
    state = runs[run_id]
    if state.get("studio_run"):
        _link_stems(jdir, STUDIO_DIR / state["studio_run"])
    _set(run_id, status="stitching")
    t = time.perf_counter()
    dstats = stitch(jdir, boxes, jdir / state["video"])
    _timed(run_id, "stitch", t)
    _set(run_id, boxes=_view(boxes), dub=dstats, status="done", save=True)


def _link_stems(jdir: Path, src: Path):
    """Link a studio run's vocals.wav and bg_noise.wav (the mix needs them) into the run, if not there yet."""
    for name in ("vocals.wav", "bg_noise.wav"):
        if not (jdir / name).exists():
            (jdir / name).symlink_to(src / name)


def stitch(jdir: Path, boxes: list[dict], video_path: Path) -> dict:
    """The cadence dub, each box on its own: its TTS clip's edge silence trimmed at whole frames (dubbing._voiced),
    matched in loudness to the original speaker in its box (dubbing._level, gain within dubbing.GAIN_RANGE), then
    dubbing._cadence_plan / _cadence_fill (plain cadence): sped up just enough to fit its box (start to end; never
    slowed down, at most MAX_SPEED; at least SPEED_FLOOR when any box needs more than SPEED_FLOOR_FROM), the clip's pauses paired with the original speaker's by
    speech progress and stretched so speech resumes where theirs does, pauses the original doesn't have shrunk
    when it needs a speed-up. A clip with no speech found is placed as it is. Placed at the box's start; the end
    of the video cuts the last. Mixed with the background (and the original vocals between boxes) by
    dubbing._mix_and_mux into dubbed_audio.wav and dubbed.mp4. Sets box["dub"] = {length (as placed), raw (the
    trimmed clip's length), slot, needed (the speed it needs alone), speed, gain, matched_pauses, compressed, stretched, end_gap, onset, overrun}.
    Returns stats."""
    orig, orig_sr = dubbing._read_wav(jdir / "vocals_16k.wav")
    track = np.zeros(int(math.ceil(len(orig) / orig_sr * dubbing.DUB_SR)) + 1, dtype=np.float32)
    starts = [b["start"] for b in boxes]
    hop = int(round(dubbing.DUB_SR * dubbing.PAUSE_FRAME))
    prepared = []  # (box index, box, clip, trimmed length, gain, plan or None)
    for k, b in enumerate(boxes):
        b.pop("dub", None)
        if not b.get("tts_file"):
            continue
        x, sr = dubbing._read_wav(jdir / b["tts_file"])
        if sr != dubbing.DUB_SR:
            x = dubbing._ffmpeg_pcm(backend_main.FFMPEG_BIN, x, sr, dubbing.DUB_SR)
        mask = dubbing._voiced(x, dubbing.DUB_SR)
        idx = np.flatnonzero(mask)
        if len(idx):
            pad = dubbing._frames(dubbing.EDGE_PAD_S)
            a, z = max(idx[0] - pad, 0), min(idx[-1] + 1 + pad, len(mask))
            x, mask = x[a * hop : z * hop], mask[a:z]
        gain = 1.0
        level = dubbing._level(x, dubbing.DUB_SR)
        if level > 0:
            ref = dubbing._level(orig[int(b["start"] * orig_sr) : int(b["end"] * orig_sr)], orig_sr)
            gain = float(np.clip(ref / level, *dubbing.GAIN_RANGE))
        x = (x * gain).astype(np.float32)
        plan = dubbing._cadence_plan([b], {b["id"]: {"x": x, "mask": mask}}, orig, orig_sr) if len(idx) else None
        prepared.append((k, b, x, gain, plan))

    fastest = min(max((p["needed"] for *_, p in prepared if p), default=1.0), MAX_SPEED)
    floor = SPEED_FLOOR if fastest > SPEED_FLOOR_FROM else 1.0
    for k, b, x, gain, plan in prepared:
        slot = b["end"] - b["start"]
        raw = len(x) / dubbing.DUB_SR
        fit = {}
        if plan:
            speed = min(max(plan["needed"], floor), MAX_SPEED)
            x, segs, info = dubbing._cadence_fill(plan["block"], plan, speed, floor, backend_main.FFMPEG_BIN, max_speed=MAX_SPEED)
            fit = {"needed": round(plan["needed"], 3), "matched_pauses": segs[0]["matched"],
                   "compressed": round(plan["compressed"][0], 3), **info}
        else:
            speed = 1.0
        at = int(round(b["start"] * dubbing.DUB_SR))
        n = max(min(len(x), len(track) - at), 0)
        track[at : at + n] += x[:n]
        length = len(x) / dubbing.DUB_SR
        until = starts[k + 1] if k + 1 < len(boxes) else len(track) / dubbing.DUB_SR
        b["dub"] = {
            "length": round(length, 3),
            "raw": round(raw, 3),
            "slot": round(slot, 3),
            "speed": round(speed, 3),
            "gain": round(gain, 3),
            **fit,
            "overrun": round(max(b["start"] + length - until, 0.0), 3),
        }
    dubbing._mix_and_mux(jdir, jdir, track, video_path, backend_main.FFMPEG_BIN, boxes)
    (jdir / "chunks.json").write_text(json.dumps(boxes, indent=2, ensure_ascii=False))
    placed = [b["dub"] for b in boxes if b.get("dub")]
    return {
        "strategy": "cadence",
        "speed_floor": floor,
        "placed": len(placed),
        "sped_up": sum(1 for d in placed if d["speed"] > 1.0),
        "max_speed": max((d["speed"] for d in placed), default=1.0),
        "matched_pauses": sum(d.get("matched_pauses", 0) for d in placed),
        "overruns": sum(1 for d in placed if d["overrun"] > 0),
        "overrun_s": round(sum(d["overrun"] for d in placed), 2),
        "speech_s": round(sum(d["length"] for d in placed), 2),
        "slot_s": round(sum(d["slot"] for d in placed), 2),
    }


def _reuse(jdir: Path, src: Path):
    """Copy a studio run's vocals_16k.wav and diarization.json (its turns after the faces fixes, genders) and link
    its video. Returns (turns, video file name)."""
    info = json.loads((src / "run.json").read_text())
    shutil.copy2(src / "vocals_16k.wav", jdir / "vocals_16k.wav")
    shutil.copy2(src / "diarization.json", jdir / "diarization.json")
    _link_stems(jdir, src)
    video = jdir / f"input{Path(info['video']).suffix}"
    video.symlink_to(src / info["video"])
    turns = json.loads((jdir / "diarization.json").read_text())["turns"]
    return [(t["speaker"], t["start"], t["end"]) for t in turns], video.name


def _faces(jdir: Path, video_path: Path, turns):
    """Faces and Light-ASD (lipsync/faces.py, on a free GPU) to fix the turns, as the studio does; if it fails,
    the audio-only turns stay."""
    log = jdir / "faces.log"
    with open(log, "w") as f:
        proc = subprocess.run([str(LIPSYNC / "run.sh"), "faces", str(jdir), video_path.name], stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip() and not l.startswith("\t")]
        (jdir / "faces.json").unlink(missing_ok=True)
        return diarization.apply_faces(jdir, turns, error=lines[-1] if lines else f"exit code {proc.returncode}")
    return diarization.apply_faces(jdir, turns)


def split_pieces(jdir: Path, turns) -> list[dict]:
    """Same-speaker turns less than SPLIT_PAUSE_S apart are joined; each of the resulting turns is cut at every
    silence of at least SPLIT_PAUSE_S inside it (vocals_16k.wav's envelope, the diarization's silence level), and
    a piece still longer than the ASR's limit is cut as the studio does (diarization._split). Each piece gets
    pause_after (the silence to the next piece, None for the last), forced_after (cut for length, not at a
    pause) and the ASR cut with diarization.PAD around it."""
    env, duration = diarization._load_envelope(jdir / "vocals_16k.wav")
    quiet = env < diarization._silence_threshold(env)
    long_pauses = [
        (a * diarization.FRAME_S, b * diarization.FRAME_S)
        for a, b in diarization._quiet_runs(quiet)
        if (b - a) * diarization.FRAME_S >= SPLIT_PAUSE_S
    ]
    short_pauses = diarization.find_pauses(env)

    joined = []
    for speaker, start, end in turns:
        if joined and joined[-1][0] == speaker and start - joined[-1][2] < SPLIT_PAUSE_S:
            joined[-1][2] = end
        else:
            joined.append([speaker, start, end])

    raw = []  # (speaker, start, end, forced cut after)
    for speaker, start, end in joined:
        cuts = [(a, b) for a, b in long_pauses if start < a and b < end]
        bounds = [start] + [x for a, b in cuts for x in (a, b)] + [end]
        for k in range(0, len(bounds), 2):
            a, b = bounds[k], bounds[k + 1]
            if b - a < MIN_PIECE_S:
                continue
            parts = diarization._split(a, b, env, short_pauses)
            raw += [(speaker, x, y, i < len(parts) - 1) for i, (x, y) in enumerate(parts)]

    pieces = []
    for i, (speaker, start, end, forced) in enumerate(raw):
        lo = start - diarization.PAD
        if i > 0:
            lo = max(lo, (raw[i - 1][2] + start) / 2)
        hi = end + diarization.PAD
        if i + 1 < len(raw):
            hi = min(hi, (end + raw[i + 1][1]) / 2)
        pieces.append({
            "id": i,
            "speaker": speaker,
            "start": round(float(start), 3),
            "end": round(float(end), 3),
            "cut_start": round(float(max(lo, 0.0)), 3),
            "cut_end": round(float(min(hi, duration)), 3),
            "pause_after": round(float(raw[i + 1][1] - end), 3) if i + 1 < len(raw) else None,
            "forced_after": forced,
            "text": None,
        })
    (jdir / "pieces.json").write_text(json.dumps(pieces, indent=2))
    return pieces


class RateLimited(RuntimeError):
    """Bodhan answered 429; `wait` is the Retry-After it sent, if any."""

    def __init__(self, message, wait=None):
        super().__init__(message)
        self.wait = wait


def transcribe(jdir: Path, pieces: list[dict], language: str, progress=None):
    """One ASR attempt per piece, no immediate retry: a junk transcript or server error is recorded as the piece's
    error (with failed_at, its time) and the next piece goes on; the caller decides when to try again. A rate limit
    (429) is not the piece's failure: the pass pauses (Retry-After, else asr.BACKOFF doubling to asr.MAX_WAIT) and
    sends it again, up to asr.RETRIES times, before it counts as failed. Counts each piece's attempts. A bad key
    or no credit (FatalASRError) stops the run."""
    key = asr.api_key("asr")
    for p, path in zip(pieces, asr._cut_chunks(jdir, pieces)):
        p["asr_attempts"] = p.get("asr_attempts", 0) + 1
        for throttled in range(asr.RETRIES + 1):
            try:
                p["text"], p["error"] = _asr_once(path, language, key), None
                p.pop("failed_at", None)
            except asr.FatalASRError:
                raise
            except RateLimited as exc:
                p["text"], p["error"], p["failed_at"] = None, str(exc), time.time()
                if throttled < asr.RETRIES:
                    time.sleep(min(exc.wait or asr.BACKOFF * 2**throttled, asr.RETRY_AFTER_MAX))
                    continue
            except Exception as exc:
                p["text"], p["error"], p["failed_at"] = None, str(exc), time.time()
            break
        if progress:
            progress()


def _asr_once(path: Path, language: str, key: str) -> str:
    """One Bodhan ASR request (as asr._transcribe_one, without its retries). Raises on a junk transcript."""
    try:
        with path.open("rb") as f:
            res = requests.post(
                asr.API_URL,
                headers={"Authorization": f"Bearer {key}"},
                data={"model": asr.MODEL, "language": language},
                files={"file": (path.name, f, "audio/wav")},
                timeout=asr.TIMEOUT,
            )
    except requests.RequestException as exc:
        raise RuntimeError(f"request failed: {exc}")
    if res.status_code == 429:
        try:
            wait = float(res.headers.get("Retry-After", ""))
        except ValueError:
            wait = None
        raise RateLimited(f"Bodhan API 429: {res.text[:300]}", wait)
    if res.status_code != 200:
        error = f"Bodhan API {res.status_code}: {res.text[:300]}"
        raise (asr.FatalASRError if res.status_code in (401, 402, 403) else RuntimeError)(error)
    text = res.json()["text"]
    junk = asr._junk_reason(text, language)
    if junk:
        raise RuntimeError(f"junk transcript ({junk}): {text[:80]!r}")
    return text


def check_cuts(jdir: Path, pieces: list[dict], language: str, target: str):
    """BOUNDARY_MODEL gives a verdict on every same-speaker cut between transcribed pieces: keep, or join
    (translating the two sides into `target` separately would hurt the translation), BOUNDARY_WINDOW pieces per request with BOUNDARY_CONTEXT
    read-only neighbours. Sets piece["cut_verdict"] and piece["cut_reason"] on the piece before each cut judged.
    Returns ({ids of the pieces before a cut to join}, stats). A window that fails merges nothing
    (stats["failed"]); a cut the reply leaves out stays (stats["unjudged"])."""
    key = review.api_key()
    system = BOUNDARY_PROMPT.format(
        source=asr.LANGUAGES.get(language, language), target=translate.LANGUAGES.get(target, target), pause=SPLIT_PAUSE_S
    )
    raw_dir = jdir / "cut_check_raw"
    raw_dir.mkdir(exist_ok=True)
    stats = {"model": BOUNDARY_MODEL, "reasoning": BOUNDARY_REASONING, "requests": 0, "reasoning_tokens": 0, "failed": 0, "unjudged": 0, "dropped": []}
    merges = set()
    for w in range(0, len(pieces), BOUNDARY_WINDOW):
        lo, hi = w, min(w + BOUNDARY_WINDOW, len(pieces))
        first = max(lo - BOUNDARY_CONTEXT, 0)
        items = [
            {
                "id": p["id"],
                "speaker": p["speaker"],
                "text": p.get("text") or "",
                "pause_after_s": p["pause_after"],
                "forced": p["forced_after"],
            }
            for p in pieces[first : hi + BOUNDARY_CONTEXT]
        ]
        todo = {
            i: {
                "after": i,
                "pause_s": pieces[i]["pause_after"],
                "forced": pieces[i]["forced_after"],
                "joined": " ".join(pieces[i]["text"].split()[-JOIN_WORDS:]) + " | "
                + " ".join(pieces[i + 1]["text"].split()[:JOIN_WORDS]),
            }
            for i in range(lo, min(hi, len(pieces) - 1))
            if pieces[i + 1]["speaker"] == pieces[i]["speaker"] and pieces[i].get("text") and pieces[i + 1].get("text")
        }
        if not todo:
            continue
        user = {"pieces": items, "cuts": list(todo.values())}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False, indent=1)}]
        try:
            reply = _openrouter(messages, key, raw_dir, stats)
        except Exception as exc:
            stats["failed"] += 1
            stats.setdefault("errors", []).append(str(exc))
            continue
        judged = set()
        for m in reply.get("cuts") or []:
            i = m.get("after") if isinstance(m, dict) else None
            if i not in todo or i in judged or m.get("verdict") not in ("keep", "join"):
                stats["dropped"].append({"cut": m, "why": "not a listed cut, judged twice, or no verdict"})
                continue
            judged.add(i)
            pieces[i]["cut_verdict"] = m["verdict"]
            pieces[i]["cut_reason"] = str(m.get("reason") or "").strip() or None
            if m["verdict"] == "join":
                merges.add(i)
        stats["unjudged"] += len(todo) - len(judged)
    stats["merged_cuts"] = len(merges)
    return merges, stats


def _openrouter(messages, key, raw_dir: Path, stats) -> dict:
    """One structured-output request to OpenRouter, with the studio's retries; each attempt is saved to raw_dir.
    Returns the parsed JSON."""
    payload = {
        "model": BOUNDARY_MODEL,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": BOUNDARY_MAX_TOKENS,
        "reasoning": BOUNDARY_REASONING,
        # plain JSON mode: a strict json_schema made Gemini flash-lite skip thinking; Gemma is free to reply in JSON mode
        "response_format": {"type": "json_object"},
    }
    error = "unknown error"
    for attempt in range(asr.RETRIES + 1):
        wait = min(asr.BACKOFF * 2**attempt, asr.MAX_WAIT)
        record = {"time": datetime.now(timezone.utc).isoformat(), "request": payload}
        try:
            res = requests.post(asr.OPENROUTER_URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=BOUNDARY_TIMEOUT)
        except requests.RequestException as exc:
            error = record["error"] = f"request failed: {exc}"
        else:
            stats["requests"] += 1
            try:
                body = res.json()
            except ValueError:
                body = {}
            record.update(status=res.status_code, body=body or res.text)
            if res.status_code == 200 and isinstance(body, dict) and body.get("choices"):
                usage = (body.get("usage") or {}).get("completion_tokens_details") or {}
                stats["reasoning_tokens"] += usage.get("reasoning_tokens") or 0
                if body["choices"][0].get("finish_reason") == "length":  # the same request would run out again
                    (raw_dir / f"{stats['requests']:04d}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
                    raise RuntimeError(f"reply cut off at {BOUNDARY_MAX_TOKENS} tokens (reasoning ran on)")
                content = (body["choices"][0].get("message") or {}).get("content") or ""
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
                try:
                    data = json.loads(text[text.find("{") : text.rfind("}") + 1])
                except ValueError:
                    data = None
                if isinstance(data, dict):
                    (raw_dir / f"{stats['requests']:04d}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
                    return data
                error = f"reply is not JSON: {content[:200]}"
            else:
                error = f"OpenRouter {res.status_code}: {res.text[:300]}"
                if res.status_code in (401, 402, 403) or (res.status_code != 429 and res.status_code < 500):
                    (raw_dir / f"{stats['requests']:04d}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
                    raise RuntimeError(error)
        (raw_dir / f"fail-{stats['requests']:04d}-{attempt}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        if attempt < asr.RETRIES:
            time.sleep(wait)
    raise RuntimeError(error)


def merge_boxes(pieces: list[dict], merges: set[int]) -> list[dict]:
    """Pieces joined across the cuts in `merges` into boxes: {id, speaker, start, end, cut_start, cut_end, text,
    parts (piece ids), inner_pauses ([{at, duration, forced, reason}] of the cuts merged away), pause_after,
    cut_verdict and cut_reason (the model's verdict on the cut after it)}. A piece whose ASR failed is a box of its
    own, with text None and the error; pieces with an empty transcript are left out."""
    groups = []
    for i, p in enumerate(pieces):
        if not (p.get("text") or p.get("error")):
            continue
        prev = groups[-1][-1] if groups else None
        if prev and prev["id"] == i - 1 and (i - 1) in merges and prev.get("text") and p.get("text"):
            groups[-1].append(p)
        else:
            groups.append([p])
    boxes = []
    for k, g in enumerate(groups):
        boxes.append({
            "id": k,
            "speaker": g[0]["speaker"],
            "start": g[0]["start"],
            "end": g[-1]["end"],
            "cut_start": g[0]["cut_start"],
            "cut_end": g[-1]["cut_end"],
            "text": " ".join(p["text"].strip() for p in g) if g[0].get("text") else None,
            "error": g[0].get("error"),
            "parts": [p["id"] for p in g],
            "inner_pauses": [
                {"at": p["end"], "duration": p["pause_after"], "forced": p["forced_after"], "reason": p.get("cut_reason")}
                for p in g[:-1]
            ],
        })
    for a, b, g in zip(boxes, boxes[1:], groups):
        a["pause_after"] = round(b["start"] - a["end"], 3)
        a["cut_verdict"], a["cut_reason"] = g[-1].get("cut_verdict"), g[-1].get("cut_reason")  # why the cut after it stays
    if boxes:
        boxes[-1]["pause_after"] = None
    return boxes


VIEW_KEYS = {
    "id", "speaker", "start", "end", "text", "text_raw", "error", "asr_attempts", "pause_after", "forced_after", "cut_verdict", "cut_reason",
    "parts", "inner_pauses", "translation", "translation_original", "translation_error", "review", "review_error",
    "tts_file", "tts_error", "tts_voice", "tts_duration", "tts_pieces", "dub",
}


def _view(items: list[dict]) -> list[dict]:
    """What the UI needs, as new dicts (a snapshot, since the step goes on changing the originals)."""
    return [{k: v for k, v in x.items() if k in VIEW_KEYS} for x in items]
