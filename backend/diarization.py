import json
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch

PIPELINE_NAME = "pyannote/speaker-diarization-3.1"
FRAME_S = 0.02

# Cleanup / chunking thresholds (seconds)
MIN_SEG = 0.3  # drop diarization segments shorter than this
INTERJECTION = 0.5  # shorter segment sandwiched by one other speaker counts as a pause
LONG_PAUSE = 2.0  # same-speaker gap at least this long always ends a run
MAX_CHUNK = 18.0  # runs longer than this are split; no chunk's speech span exceeds it
CUT_PAUSE = 1.0  # a long run is cut at the last pause at least this long within MAX_CHUNK
MIN_PAUSE = 0.5  # silent stretches at least this long are recorded as pauses
MIN_HEAD = 1.0  # a chunk never ends less than this far after its start
SILENCE_DB = -30.0  # frames this far below the file's 95th-percentile level are silence
PAD = 0.15  # padding added around each chunk for the ASR cut
SUSTAIN = 0.2  # window for the lowest-sustained-energy fallback
FALLBACK_WINDOW = 6.0  # no usable pause: cut at the quietest point in the last this-many seconds

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from pyannote.audio import Pipeline

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is not set")
        try:
            pipe = Pipeline.from_pretrained(PIPELINE_NAME, token=token)
        except TypeError:
            pipe = Pipeline.from_pretrained(PIPELINE_NAME, use_auth_token=token)
        if pipe is None:
            raise RuntimeError(
                f"could not load {PIPELINE_NAME}; check HF_TOKEN and that the model terms are accepted"
            )
        pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        _pipeline = pipe
    return _pipeline


def diarize_vocals(jdir: Path, vocals_path: Path, ffmpeg_bin: str):
    """Downsample vocals to 16 kHz mono, diarize, clean up. Returns [(speaker, start, end)]."""
    wav16 = jdir / "vocals_16k.wav"
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(vocals_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav16)],
        check=True,
        capture_output=True,
    )

    # preloaded in memory: pyannote's built-in file decoding needs torchcodec
    data, sr = _read_wav(wav16)
    waveform = torch.from_numpy(data).unsqueeze(0)
    out = get_pipeline()({"waveform": waveform, "sample_rate": sr})
    annotation = getattr(out, "speaker_diarization", out)
    raw = [(label, seg.start, seg.end) for seg, _, label in annotation.itertracks(yield_label=True)]

    turns = _relabel(_clean(_flatten(raw)))

    payload = {
        "num_speakers": len({t[0] for t in turns}),
        "turns": [{"speaker": s, "start": round(a, 3), "end": round(b, 3)} for s, a, b in turns],
    }
    (jdir / "diarization.json").write_text(json.dumps(payload, indent=2))
    return turns


def make_chunks(jdir: Path, turns):
    """Detect pauses over the whole file, build ASR chunks from cleaned turns, write pauses.json and chunks.json."""
    env, duration = _load_envelope(jdir / "vocals_16k.wav")
    pauses = find_pauses(env)

    payload = {
        "silence_db": SILENCE_DB,
        "min_pause": MIN_PAUSE,
        "count": len(pauses),
        "total_seconds": round(sum(e - s for s, e in pauses), 3),
        "pauses": [{"start": round(s, 3), "end": round(e, 3), "duration": round(e - s, 3)} for s, e in pauses],
    }
    (jdir / "pauses.json").write_text(json.dumps(payload, indent=2))

    chunks = build_chunks(turns, env, pauses, duration)
    (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2))
    return chunks


def _flatten(raw):
    """One label per moment: overlaps are cut at their midpoint, nested segments are dropped."""
    out = []
    for label, start, end in sorted(raw, key=lambda s: (s[1], s[2])):
        if out and start < out[-1][2]:
            if end <= out[-1][2]:
                continue
            mid = min(max((start + out[-1][2]) / 2, out[-1][1]), out[-1][2])
            out[-1] = (out[-1][0], out[-1][1], mid)
            start = mid
        out.append((label, start, end))
    return out


def _clean(segs):
    segs = [s for s in segs if s[2] - s[1] >= MIN_SEG]
    keep = []
    for i, (label, start, end) in enumerate(segs):
        if end - start < INTERJECTION and 0 < i < len(segs) - 1 and segs[i - 1][0] == segs[i + 1][0] != label:
            continue
        keep.append((label, start, end))
    return keep


def _relabel(segs):
    """Speakers become 1..n in order of first appearance."""
    ids: dict = {}
    out = []
    for label, start, end in segs:
        ids.setdefault(label, len(ids) + 1)
        out.append((ids[label], start, end))
    return out


def _read_wav(path: Path):
    """Mono 16-bit PCM wav -> (float32 samples in [-1, 1], sample rate)."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data, sr


def _load_envelope(path: Path):
    data, sr = _read_wav(path)
    hop = int(sr * FRAME_S)
    n = len(data) // hop
    if n == 0:
        return np.zeros(1, dtype=np.float32), len(data) / sr
    frames = data[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames**2).mean(axis=1))
    return np.convolve(rms, np.ones(5) / 5, mode="same"), len(data) / sr


def _quiet_runs(mask):
    """[start, end) frame indices of each consecutive True stretch."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def find_pauses(env):
    """Every silent stretch of at least MIN_PAUSE in the whole file, as time-sorted [(start, end)]."""
    threshold = np.percentile(env, 95) * 10 ** (SILENCE_DB / 20)
    return [
        (a * FRAME_S, b * FRAME_S)
        for a, b in _quiet_runs(env < threshold)
        if (b - a) * FRAME_S >= MIN_PAUSE
    ]


def _quiet_point(env, lo, hi):
    """Time of the lowest SUSTAIN-averaged energy between lo and hi."""
    w = max(int(SUSTAIN / FRAME_S), 1)
    i0 = int(lo / FRAME_S)
    seg = env[i0 : min(int(hi / FRAME_S), len(env))]
    if len(seg) < w:
        return (lo + hi) / 2
    sustained = np.convolve(seg, np.ones(w) / w, mode="valid")
    t = (i0 + int(np.argmin(sustained)) + w // 2) * FRAME_S + FRAME_S / 2
    return min(max(t, lo), hi)


def _cut_point(start, end, env, pauses):
    """Where the chunk starting at `start` ends. Returns (a, b): this chunk ends at a, the next starts at b."""
    limit = start + MAX_CHUNK
    cands = [(s, e) for s, e in pauses if start + MIN_HEAD <= s <= limit and e < end]

    long_pauses = [p for p in cands if p[1] - p[0] >= CUT_PAUSE]
    if long_pauses:
        return long_pauses[-1]  # the last one, so the chunk is as long as possible

    if cands:  # no pause over CUT_PAUSE: the longest shorter one, latest on ties
        return max(cands, key=lambda p: (p[1] - p[0], p[0]))

    t = _quiet_point(env, limit - FALLBACK_WINDOW, limit)
    return t, t


def _split(start, end, env, pauses):
    """Greedily cut a run into chunks of at most MAX_CHUNK, each ending at a pause where possible."""
    out = []
    while end - start > MAX_CHUNK:
        a, b = _cut_point(start, end, env, pauses)
        out.append((start, a))
        start = b
    out.append((start, end))
    return out


def build_chunks(turns, env, pauses, duration):
    # speaker changes and long pauses always end a run
    runs = []
    for speaker, start, end in turns:
        if runs and runs[-1][0] == speaker and start - runs[-1][2] < LONG_PAUSE:
            runs[-1][2] = end
        else:
            runs.append([speaker, start, end])

    pieces = [(speaker, a, b) for speaker, start, end in runs for a, b in _split(start, end, env, pauses)]

    chunks = []
    for i, (speaker, start, end) in enumerate(pieces):
        lo = start - PAD
        if i > 0:
            lo = max(lo, (pieces[i - 1][2] + start) / 2)
        hi = end + PAD
        if i + 1 < len(pieces):
            hi = min(hi, (end + pieces[i + 1][1]) / 2)
        chunks.append(
            {
                "id": i,
                "speaker": speaker,
                # float(): cut points come from numpy, and numpy scalars leak into later stages
                "start": round(float(start), 3),
                "end": round(float(end), 3),
                "cut_start": round(float(max(lo, 0.0)), 3),
                "cut_end": round(float(min(hi, duration)), 3),
                "text": None,
            }
        )
    return chunks
