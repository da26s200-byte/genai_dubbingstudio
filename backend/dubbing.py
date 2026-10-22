import json
import math
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DUB_SR = 24000  # TTS output rate; clips are fitted and laid out at this rate
OUT_SR = 44100  # final mix rate, the same as audio.wav / bg_noise.wav
FRAME_S = 0.01  # RMS frame for pause detection in TTS audio (fine enough for gaps between words)
FADE_S = 0.03  # fade-out when a clip has to be cut off
GAIN_RANGE = (0.25, 4.0)  # loudness match to the original speaker is clamped to this


@dataclass
class FitParams:
    """Everything that decides how a TTS clip is fitted to its slot. Tunable from the debug panel."""

    silence_db: float = -35.0  # TTS frames this far below the clip's 95th-percentile level are silent
    min_gap: float = 0.1  # silent stretches at least this long are pauses, including gaps between words
    compress_factor: float = 4.0  # a pause can shrink to 1/compress_factor of its length ...
    compress_max_cut: float = 0.3  # ... but loses at most this many seconds
    borrow_max: float = 1.0  # a chunk may run at most this far into the silence after / before its slot
    speed_quantile: float = 0.95  # global speed = this quantile of the speeds chunks need (1.0 = the highest)
    max_speed: float = 2.0  # cap on the global and per-chunk speed-up; beyond it the clip is cut
    stretch_power: float = 2.0  # pauses in short clips grow by k * p**stretch_power (quadratic)
    stretch_max_pause: float = 1.5  # stretching never takes a pause beyond this
    segment_speed: bool = False  # per-chunk speeds kept close together, instead of one global speed
    seg_max_speed: float = 1.5  # segment mode: no chunk is sped up beyond this; what still doesn't fit is cut
    seg_step: float = 0.1  # segment mode: neighbouring chunks' speeds differ by at most this
    seg_spread: float = 0.3  # segment mode: every chunk's speed is within this of the fastest one
    merge_gap: float = 1.0  # consecutive chunks of one speaker less than this apart are fitted as one unit


# Saved configurations, loadable from the debug panel. Values not listed fall back to the defaults above.
PRESETS = {
    # the defaults before 2026-10-20's tuning: highest needed speed, 50 ms min pause, no merging
    "baseline (2026-10-20)": {
        "merge_gap": 0.0,
        "silence_db": -35.0,
        "min_gap": 0.05,
        "compress_factor": 4.0,
        "compress_max_cut": 0.3,
        "borrow_max": 1.0,
        "speed_quantile": 1.0,
        "max_speed": 2.0,
        "stretch_power": 2.0,
        "stretch_max_pause": 1.5,
    },
}


def params_from(values: dict | None) -> FitParams:
    """FitParams from a (partial) dict; unknown keys are ignored."""
    merged = asdict(FitParams())
    for k, v in (values or {}).items():
        if k in merged and v is not None and v != "":
            merged[k] = bool(v) if isinstance(merged[k], bool) else float(v)
    return FitParams(**merged)


def build_dub(
    jdir: Path,
    chunks: list[dict],
    video_path: Path | None,
    ffmpeg_bin: str,
    params: FitParams | None = None,
    out_dir: Path | None = None,
    write_video: bool = True,
    write_chunks: bool = True,
) -> dict:
    """Fit every chunk's stored TTS clip (tts/<id>.wav) to its slot, lay them on a timeline, mix with
    bg_noise and (optionally) mux dubbed.mp4. Consecutive chunks of one speaker less than merge_gap apart
    are fitted as one unit over their whole span. Makes no API requests, so it can be re-run with other
    params. Sets chunk["dub"] (fit details of its unit) or chunk["dub_error"]. Outputs go to out_dir
    (default: jdir)."""
    p = params or FitParams()
    out_dir = out_dir or jdir
    out_dir.mkdir(exist_ok=True)
    dub_dir = out_dir / "dub"
    dub_dir.mkdir(exist_ok=True)
    for old in dub_dir.glob("*.wav"):  # units change with merge_gap; don't leave clips of an earlier fit
        old.unlink()

    orig, orig_sr = _read_wav(jdir / "vocals_16k.wav")
    duration = len(orig) / orig_sr

    # 1. analyse every stored TTS clip: trim edge silence, find pauses
    clips = {}
    for c in chunks:
        c.pop("dub", None)
        c.pop("dub_error", None)
        if not c.get("tts_file"):
            continue
        try:
            x, sr = _read_wav(jdir / c["tts_file"])
            if sr != DUB_SR:
                x = _ffmpeg_pcm(ffmpeg_bin, x, sr, DUB_SR)
            clip = _analyse(x, DUB_SR, p)
        except Exception as exc:
            c["dub_error"] = str(exc)
            continue
        if not clip["speech"]:
            c["dub_error"] = "TTS audio is silent"
            continue
        clips[c["id"]] = clip

    # 2. loudness: each chunk's clip is matched to the original speaker in its own slot
    gains = {}
    for c in chunks:
        clip = clips.get(c["id"])
        if clip:
            y = _join(clip["speech"], clip["pauses"], DUB_SR)
            a, b = int(c["start"] * orig_sr), int(c["end"] * orig_sr)
            gain = 1.0
            if _level(y, DUB_SR) > 0:
                gain = float(np.clip(_level(orig[a:b], orig_sr) / _level(y, DUB_SR), *GAIN_RANGE))
            gains[c["id"]] = gain

    # 3. fitting units: consecutive chunks of one speaker less than merge_gap apart become one clip
    units = _units(chunks, clips, p.merge_gap)
    uclips = {
        u["id"]: _merge([clips[i] for i in u["ids"]], [gains[i] for i in u["ids"]], u["gaps"], p)
        for u in units
        if u["fitted"]
    }

    # 4. silence each unit may borrow: half of each neighbouring gap, at most borrow_max
    before, after = _borrowable(units, duration, p.borrow_max)

    # 5. the speed each unit needs after compressing pauses and borrowing silence, then one global speed
    # or (segment_speed) a speed per unit
    needed = {}
    for i, u in enumerate(units):
        clip = uclips.get(u["id"])
        if clip:
            window = (u["end"] - u["start"]) + before[i] + after[i]
            needed[u["id"]] = (clip["length"] - clip["compressible"]) / window if window > 0 else p.max_speed
    speed = 1.0
    if needed:
        q = min(max(p.speed_quantile, 0.0), 1.0)
        speed = min(max(float(np.quantile(list(needed.values()), q)), 1.0), p.max_speed)
    speeds = _segment_speeds(units, uclips, needed, p) if p.segment_speed else {}

    # 6. render each unit at its speed, then place it on the timeline
    by_id = {c["id"]: c for c in chunks}
    fits = []
    track = np.zeros(int(math.ceil(duration * DUB_SR)) + 1, dtype=np.float32)
    for i, u in enumerate(units):
        clip = uclips.get(u["id"])
        if not clip:
            continue
        slot = float(u["end"] - u["start"])
        try:
            if p.segment_speed:  # the unit's speed is final: no extra per-unit speed-up, cut instead
                s = speeds[u["id"]]
                y, info = _render(clip, slot, before[i], after[i], s, s, p, ffmpeg_bin)
            else:
                y, info = _render(clip, slot, before[i], after[i], speed, p.max_speed, p, ffmpeg_bin)
        except Exception as exc:
            for cid in u["ids"]:
                by_id[cid]["dub_error"] = str(exc)
            continue

        _write_wav(dub_dir / f"{u['id']:04d}.wav", y, DUB_SR)
        at = max(int(round((float(u["start"]) - info["borrowed_before"]) * DUB_SR)), 0)
        n = min(len(y), len(track) - at)
        track[at : at + n] += y[:n]
        info = {
            **info,
            "needed_speed": round(float(needed[u["id"]]), 3),
            "unit": u["id"],
            "unit_chunks": len(u["ids"]),
            "unit_start": u["start"],
        }
        fits.append(info)
        for cid in u["ids"]:
            by_id[cid]["dub"] = {**info, "gain": round(gains[cid], 3)}

    # 5. mix with the background and mux the video
    _mix_and_mux(jdir, out_dir, track, video_path if write_video else None, ffmpeg_bin)

    if write_chunks:
        (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))

    # counts below are per fitting unit, except fitted / failed, which count chunks
    return {
        "speed_mode": "segment" if p.segment_speed else "global",
        "global_speed": None if p.segment_speed else round(speed, 3),
        "fitted": sum(1 for c in chunks if c.get("dub")),
        "failed": sum(1 for c in chunks if c.get("dub_error")),
        "units": len(fits),
        "merged": sum(1 for d in fits if d["unit_chunks"] > 1),
        "min_speed_used": min((d["speed"] for d in fits), default=None),
        "max_speed_used": max((d["speed"] for d in fits), default=None),
        "borrowed": sum(1 for d in fits if d["borrowed_before"] or d["borrowed_after"]),
        "padded": sum(1 for d in fits if d["end_pad"] > 0.05),
        "cut": sum(1 for d in fits if d["cut"] > 0),
        "params": asdict(p),
    }


def _mix_and_mux(jdir: Path, out_dir: Path, track, video_path: Path | None, ffmpeg_bin: str):
    """24 kHz mono dub track -> 44.1 kHz stereo, mixed with bg_noise.wav: dubbed_vocals.wav, dubbed_audio.wav
    and, with a video, dubbed.mp4 with the translated (default) and the original audio track."""
    dub = _ffmpeg_pcm(ffmpeg_bin, track, DUB_SR, OUT_SR)
    dub = np.repeat(dub[:, None], 2, axis=1)
    bg = _decode(ffmpeg_bin, jdir / "bg_noise.wav", OUT_SR, 2)
    n = max(len(dub), len(bg))
    dub = np.pad(dub, ((0, n - len(dub)), (0, 0)))
    bg = np.pad(bg, ((0, n - len(bg)), (0, 0)))
    mix = dub + bg
    peak = float(np.abs(mix).max()) if len(mix) else 0.0
    if peak > 0.99:  # scale the whole mix down rather than clip
        mix *= 0.99 / peak

    _write_wav(out_dir / "dubbed_vocals.wav", dub, OUT_SR)
    _write_wav(out_dir / "dubbed_audio.wav", mix, OUT_SR)

    if video_path:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-i", str(video_path), "-i", str(out_dir / "dubbed_audio.wav"),
                # the dub is track 0 and the default, so players that only play one track play the dub
                "-map", "0:v:0", "-map", "1:a:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-metadata:s:a:0", "title=Translated", "-metadata:s:a:1", "title=Original",
                "-disposition:a:0", "default", "-disposition:a:1", "0",
                "-movflags", "+faststart",
                str(out_dir / "dubbed.mp4"),
            ],
            check=True,
            capture_output=True,
        )


# Fitting strategies of the studio flow's speed-up-only dub (build_speed_dub)
MAX_SPEED = 1.65  # every strategy: no unit is sped up beyond this; what still doesn't fit runs past its slot
MERGE_GAP = 0.8  # merged: same-speaker neighbours less than this far apart form one block
BAND = 0.2  # banded: every unit's speed is at least the fastest unit's speed minus this
STRETCH_PAUSE = 0.5  # banded: pauses inside a sped-up clip at least this long are stretched ...
STRETCH_PAUSE_FINE = 0.25  # ... banded_fine: or at least this long, so single sentences can stretch too
STRETCH_MAX = 1.5  # ... but never beyond this; what's still missing stays as silence at the end
PAUSE_DB = -35.0  # banded: TTS frames this far below the clip's 95th-percentile level are silent
PAUSE_FRAME = 0.01  # banded: RMS frame for pause detection in TTS audio
_BANDED = (
    f"Merged, then every unit is sped up to at least the fastest unit's speed minus {BAND}x, so the pace "
    "stays even. A unit that ends before its slot (sped up beyond what it needs, or its speech is shorter) is "
    "filled: first the gaps between its segments get back their original length, then its pauses of {pause} s "
    f"or more are stretched by k*x^2 (x = pause length, k shared by the unit), each to at most {STRETCH_MAX} s; "
    "what's still missing stays as silence at the end."
)
STRATEGIES = {
    "vanilla": (
        f"Each segment on its own: its clip is sped up just enough to fit its slot, at most {MAX_SPEED}x "
        "(beyond that it runs past its slot), never slowed down."
    ),
    "merged": (
        f"After vanilla, neighbouring segments of the same speaker less than {MERGE_GAP} s apart form a block if "
        "any of them needs a speed-up. The block keeps the original gaps as silence and is sped up as a whole to "
        "fit from its first segment's start to its last one's end. Blocks that already fit stay as in vanilla."
    ),
    "banded": _BANDED.format(pause=STRETCH_PAUSE),
    "banded_fine": _BANDED.format(pause=STRETCH_PAUSE_FINE),
}


def build_speed_dub(
    jdir: Path, chunks: list[dict], video_path: Path | None, ffmpeg_bin: str, strategy: str = "vanilla"
) -> dict:
    """Speed-up only (studio flow). Each chunk's TTS clip (tts/<id>.wav, as it is: no trimming, no pause
    changes) is matched in loudness to the original speaker; then each fitting unit (one chunk in vanilla, or
    a block of close same-speaker neighbours in merged / banded, see STRATEGIES) is sped up just enough to
    fit its span, at most MAX_SPEED (banded: at least the speed floor, then gaps and pauses stretched to fill
    it), never slowed down and never cut, placed at its start and mixed with bg_noise. Sets chunk["dub"] = {slot, tts_duration,
    vanilla_speed, speed, duration, gain, unit, unit_size} (banded adds needed_speed, stretched, restored,
    end_gap) or chunk["dub_error"]. Makes no API requests."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown fitting strategy: {strategy}")
    banded = strategy in ("banded", "banded_fine")
    min_pause = STRETCH_PAUSE_FINE if strategy == "banded_fine" else STRETCH_PAUSE
    dub_dir = jdir / "dub"
    dub_dir.mkdir(exist_ok=True)
    for old in dub_dir.glob("*.wav"):  # units change with the strategy; don't leave clips of an earlier fit
        old.unlink()

    orig, orig_sr = _read_wav(jdir / "vocals_16k.wav")
    track = np.zeros(int(math.ceil(len(orig) / orig_sr * DUB_SR)) + 1, dtype=np.float32)

    # 1. every clip, loudness-matched, with its vanilla speed
    clips = {}
    for c in chunks:
        c.pop("dub", None)
        c.pop("dub_error", None)
        if not c.get("tts_file"):
            continue
        try:
            x, sr = _read_wav(jdir / c["tts_file"])
            if sr != DUB_SR:
                x = _ffmpeg_pcm(ffmpeg_bin, x, sr, DUB_SR)
            if not len(x):
                raise ValueError("TTS audio is empty")
        except Exception as exc:
            c["dub_error"] = str(exc)
            continue
        gain = 1.0
        a, b = int(c["start"] * orig_sr), int(c["end"] * orig_sr)
        if _level(x, DUB_SR) > 0:
            gain = float(np.clip(_level(orig[a:b], orig_sr) / _level(x, DUB_SR), *GAIN_RANGE))
        slot = float(c["end"] - c["start"])
        length = len(x) / DUB_SR
        clips[c["id"]] = {
            "x": (x * gain).astype(np.float32),
            "gain": gain,
            "slot": slot,
            "length": length,
            "vanilla": _fit_speed(length, slot),
        }

    # 2. fitting units: lists of chunks, in time order
    with_clip = [c for c in chunks if c["id"] in clips]
    units = [[c] for c in with_clip]
    if strategy == "merged" or banded:
        units = []
        for c in with_clip:  # chains of same-speaker neighbours less than MERGE_GAP apart
            prev = units[-1][-1] if units else None
            if prev and c.get("speaker") == prev.get("speaker") and c["start"] - prev["end"] < MERGE_GAP:
                units[-1].append(c)
            else:
                units.append([c])
        # a chain where everything already fits stays as single segments
        units = [u for chain in units for u in (
            [chain] if any(clips[c["id"]]["vanilla"] > 1.0 for c in chain) else [[c] for c in chain]
        )]

    # 3. each unit's audio: its clips with the original gaps between them as silence, and the speed it needs
    blocks = []
    for u in units:
        parts, offsets, gaps, pos = [], [], [], 0
        for k, c in enumerate(u):
            if k:
                gap = max(float(c["start"] - u[k - 1]["end"]), 0.0)
                n = int(round(gap * DUB_SR))
                parts.append(np.zeros(n, dtype=np.float32))
                gaps.append((pos, n))
                pos += n
            parts.append(clips[c["id"]]["x"])
            offsets.append(pos)
            pos += len(clips[c["id"]]["x"])
        block = np.concatenate(parts)
        span = float(u[-1]["end"] - u[0]["start"])
        blocks.append((block, span, _fit_speed(len(block) / DUB_SR, span), offsets, gaps))

    # banded: no unit is more than BAND slower than the fastest one (at most MAX_SPEED)
    floor = max(min(max((b[2] for b in blocks), default=1.0), MAX_SPEED) - BAND, 1.0) if banded else 1.0

    # 4. each unit sped up as a whole; banded fills a unit that would end early (gaps, then pauses)
    for u, (block, span, needed, offsets, gaps) in zip(units, blocks):
        speed = min(max(needed, floor), MAX_SPEED)
        stretch, inserts = None, []
        try:
            y = _ffmpeg_pcm(ffmpeg_bin, block, DUB_SR, DUB_SR, _atempo_chain(speed)) if speed > 1.0 else block
            if banded:
                y, inserts, stretch = _fill_span(y, span, speed, gaps, min_pause)
        except Exception as exc:
            for c in u:
                c["dub_error"] = str(exc)
            continue

        _write_wav(dub_dir / f"{u[0]['id']:04d}.wav", y, DUB_SR)
        at = min(int(round(float(u[0]["start"]) * DUB_SR)), len(track))
        n = min(len(y), len(track) - at)
        track[at : at + n] += y[:n]
        for c, o in zip(u, offsets):
            clip = clips[c["id"]]
            a, b = o / speed, (o + len(clip["x"])) / speed  # the clip in the sped-up audio, before filling
            added = sum(n for p, n in inserts if a < p < b) / DUB_SR  # its own stretched pauses
            c["dub"] = {
                "slot": round(clip["slot"], 3),
                "tts_duration": round(clip["length"], 3),
                "vanilla_speed": round(clip["vanilla"], 3),
                "speed": round(speed, 3),
                "duration": round(clip["length"] / speed + added, 3),
                "gain": round(clip["gain"], 3),
                "unit": u[0]["id"],
                "unit_size": len(u),
            }
            if stretch is not None:
                c["dub"].update(needed_speed=round(needed, 3), **stretch)

    _mix_and_mux(jdir, jdir, track, video_path, ffmpeg_bin)
    (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))

    speeds = sorted(c["dub"]["speed"] for c in chunks if c.get("dub"))
    return {
        "strategy": strategy,
        "speed_floor": round(floor, 3) if banded else None,
        "fitted": len(speeds),
        "failed": sum(1 for c in chunks if c.get("dub_error")),
        "units": len(units),
        "merged": sum(1 for u in units if len(u) > 1),
        "sped_up": sum(1 for v in speeds if v > 1.0),
        "min_speed": speeds[0] if speeds else None,
        "median_speed": float(np.median(speeds)) if speeds else None,
        "max_speed": speeds[-1] if speeds else None,
    }


def _fill_span(y, span, speed, gaps, min_pause):
    """Banded: lengthen a unit that ends before `span`. First the gaps between its clips (`gaps`: (start,
    length) in samples of the unit before the speed-up, shrunk by `speed`) get back their original length;
    then its inner pauses of at least `min_pause` are stretched: a pause of length x grows by k * x**2
    (k shared, solved by bisection), to at most STRETCH_MAX. Returns (audio, inserts, {stretched, restored,
    end_gap}): inserts are (position in y, samples) of the silence added; stretched is all seconds added
    (restored is the gaps' part of it), end_gap what's still missing at the end."""
    sr = DUB_SR
    missing = span - len(y) / sr
    inserts = []

    # 1. the gaps between the clips back to their original length (in their middle)
    want = [n * (1 - 1 / speed) for _, n in gaps]
    if missing > PAUSE_FRAME and sum(want) > 0:
        scale = min(1.0, missing * sr / sum(want))
        inserts = [(int(round((p + n / 2) / speed)), int(round(w * scale))) for (p, n), w in zip(gaps, want)]
        inserts = [(p, n) for p, n in inserts if n > 0]
    restored = sum(n for _, n in inserts) / sr
    missing -= restored

    def result(extra):
        out = _insert_silence(y, sorted(inserts + extra))
        return out, inserts + extra, {
            "stretched": round(len(out) / sr - len(y) / sr, 3),
            "restored": round(restored, 3),
            "end_gap": round(max(span - len(out) / sr, 0.0), 3),
        }

    if missing <= PAUSE_FRAME:
        return result([])

    # 2. the inner pauses (found in the audio with its gaps restored)
    z = _insert_silence(y, inserts)
    hop = int(sr * PAUSE_FRAME)
    n = len(z) // hop
    rms = np.sqrt((z[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) if n else np.zeros(0)
    loud = rms >= (np.percentile(rms, 95) * 10 ** (PAUSE_DB / 20) if n else 0)
    pauses = [  # (start sample in z, length s) of silent runs inside the unit, not at its edges
        (a * hop, (b - a) * PAUSE_FRAME)
        for a, b in _runs(~loud)
        if a > 0 and b < n and (b - a) * PAUSE_FRAME >= min_pause
    ]
    room = [max(STRETCH_MAX - x, 0.0) for _, x in pauses]
    if not pauses or sum(room) <= 0:
        return result([])

    def added(k):
        return sum(min(k * x * x, r) for (_, x), r in zip(pauses, room))

    if added(1e9) <= missing:  # every pause at its cap
        grow = room
    else:
        lo, hi = 0.0, 1.0
        while added(hi) < missing:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if added(mid) < missing else (lo, mid)
        grow = [min(hi * x * x, r) for (_, x), r in zip(pauses, room)]

    def to_y(q):  # a position in z back to y; inside a restored gap, that gap's position
        shift = 0
        for p, m in inserts:
            if q < p + shift:
                break
            if q < p + shift + m:
                return p
            shift += m
        return q - shift

    # silence inserted in the middle of each pause
    return result([(to_y(start + int(x * sr / 2)), int(round(g * sr))) for (start, x), g in zip(pauses, grow)])


def _insert_silence(y, inserts):
    """y with zeros of the given lengths inserted at the given positions ((position, samples), sorted)."""
    parts, pos = [], 0
    for p, m in inserts:
        parts += [y[pos:p], np.zeros(m, dtype=np.float32)]
        pos = p
    parts.append(y[pos:])
    return np.concatenate(parts)


def _fit_speed(length, slot):
    """The speed-up a clip of `length` needs to fit `slot`: at least 1 (never slowed down), no cap."""
    return max(1.0, length / slot) if slot > 0 else 1.0


def _analyse(x, sr, p: FitParams):
    """Trim edge silence and split at pauses. Returns speech pieces (len(pauses) + 1 of them), pause
    lengths in seconds, total length after trimming, and how much the pauses could be compressed."""
    raw = len(x) / sr
    hop = int(sr * FRAME_S)
    n = len(x) // hop
    empty = {"raw": raw, "trimmed": raw, "speech": [], "pauses": [], "length": 0.0, "compressible": 0.0}
    if n == 0:
        return empty
    env = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    env = np.convolve(env, np.ones(3) / 3, mode="same")
    voiced = env >= np.percentile(env, 95) * 10 ** (p.silence_db / 20)
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return empty
    first, last = idx[0], idx[-1]

    speech, pauses, cur = [], [], first
    for a, b in _runs(~voiced[first : last + 1]):
        a, b = a + first, b + first
        if (b - a) * FRAME_S < p.min_gap:
            continue
        speech.append(x[cur * hop : a * hop])
        pauses.append(float((b - a) * FRAME_S))
        cur = b
    speech.append(x[cur * hop : (last + 1) * hop])

    length = sum(len(s) for s in speech) / sr + sum(pauses)
    compressible = sum(_compress_room(q, p) for q in pauses)
    return {
        "raw": raw,
        "trimmed": raw - length,
        "speech": speech,
        "pauses": pauses,
        "length": length,
        "compressible": compressible,
    }


def _units(chunks, clips, merge_gap):
    """Fitting units in timeline order. A run of consecutive chunks of one speaker, each starting less than
    merge_gap after the previous one ends, is one unit over the whole span (`gaps` holds the gaps between
    them). A chunk without a clip is a unit of its own that isn't fitted, and it breaks a run."""
    units = []
    for c in chunks:
        u = units[-1] if units else None
        fitted = c["id"] in clips
        if u and u["fitted"] and fitted and u["speaker"] == c["speaker"] and c["start"] - u["end"] < merge_gap:
            u["ids"].append(c["id"])
            u["gaps"].append(max(float(c["start"] - u["end"]), 0.0))
            u["end"] = c["end"]
        else:
            units.append(
                {
                    "id": c["id"],
                    "ids": [c["id"]],
                    "speaker": c["speaker"],
                    "start": c["start"],
                    "end": c["end"],
                    "gaps": [],
                    "fitted": fitted,
                }
            )
    return units


def _merge(parts, gains, gaps, p: FitParams):
    """One clip from a unit's analysed chunk clips: each scaled by its gain, joined with the original gap
    between the chunks (at least min_gap) as an ordinary pause that can be compressed or stretched."""
    speech, pauses = [], []
    for i, (clip, g) in enumerate(zip(parts, gains)):
        if i:
            pauses.append(max(gaps[i - 1], p.min_gap))
        speech += [s * g for s in clip["speech"]]
        pauses += clip["pauses"]
    return {
        "raw": sum(c["raw"] for c in parts),
        "trimmed": sum(c["trimmed"] for c in parts),
        "speech": speech,
        "pauses": pauses,
        "length": sum(len(s) for s in speech) / DUB_SR + sum(pauses),
        "compressible": sum(_compress_room(q, p) for q in pauses),
    }


def _render(clip, slot, before, after, speed, max_speed, p: FitParams, ffmpeg_bin):
    """Fit one analysed clip into `slot` seconds at `speed`:
    too long -> compress pauses, then borrow silence after/before the slot, then (if `speed` was capped)
    speed this clip up further, up to `max_speed`, then cut.
    too short -> stretch pauses quadratically (k * p**power), then pad silence at the end."""
    sr = DUB_SR
    speech_len = sum(len(s) for s in clip["speech"]) / sr
    pauses = list(clip["pauses"])
    length = clip["length"]
    pre_target = speed * slot  # length before speeding up that lands exactly on the slot

    used_before = used_after = 0.0
    k = None
    if length > pre_target:
        pauses = _compress(pauses, length - pre_target, p)
        over = (speech_len + sum(pauses)) / speed - slot
        if over > 0:
            used_after = min(after, over)
            used_before = min(before, over - used_after)
    elif length < pre_target:
        pauses, k = _stretch(pauses, pre_target - length, p)

    window = slot + used_before + used_after
    y = _join(clip["speech"], pauses, sr)
    clip_speed = speed
    if len(y) / sr / speed > window + 1e-3:  # speed was capped below what this clip needs
        clip_speed = min(len(y) / sr / window, max_speed)

    if abs(clip_speed - 1) > 0.005:
        y = _ffmpeg_pcm(ffmpeg_bin, y, sr, sr, _atempo_chain(clip_speed))

    n_win = int(round(window * sr))
    end_pad = cut = 0.0
    if len(y) < n_win:
        end_pad = (n_win - len(y)) / sr
        y = np.pad(y, (0, n_win - len(y)))
    elif len(y) > n_win:
        cut = (len(y) - n_win) / sr
        y = y[:n_win].copy()
        if cut > 0.01:  # more than rounding: fade out instead of a hard stop
            fade = min(int(FADE_S * sr), len(y))
            y[len(y) - fade :] *= np.linspace(1, 0, fade, dtype=np.float32)

    info = {
        "tts_seconds": round(clip["raw"], 3),
        "edge_silence_trimmed": round(clip["trimmed"], 3),
        "slot_seconds": round(slot, 3),
        "pause_count": len(pauses),
        "pauses_before": round(sum(clip["pauses"]), 3),
        "pauses_after": round(sum(pauses), 3),
        "stretch_k": None if k is None else round(k, 4),
        "borrowed_before": round(used_before, 3),
        "borrowed_after": round(used_after, 3),
        "speed": round(clip_speed, 3),
        "end_pad": round(end_pad, 3),
        "cut": round(cut if cut > 0.01 else 0.0, 3),
    }
    return y.astype(np.float32), info


def _segment_speeds(chunks, clips, needed, p: FitParams):
    """Per-unit speeds for segment_speed (`chunks` here are the fitting units). Each one aims for the speed
    it needs (needed_speed), or, when it
    needs less than 1x, for the slow-down that fills its slot with its natural pauses (never above 1x).
    Targets are capped at seg_max_speed, then only raised, never lowered, until every speed is within
    seg_spread of the fastest and neighbouring chunks (in timeline order, chunks without a clip skipped)
    differ by at most seg_step. Raising never passes the fastest speed, so the cap still holds."""
    ids, s = [], []
    for c in chunks:
        clip = clips.get(c["id"])
        if not clip:
            continue
        slot = c["end"] - c["start"]
        natural = clip["length"] / slot if slot > 0 else p.seg_max_speed
        ids.append(c["id"])
        s.append(min(max(needed[c["id"]], min(natural, 1.0)), p.seg_max_speed))
    if not s:
        return {}
    floor = max(s) - p.seg_spread
    s = [max(v, floor) for v in s]
    for i in range(1, len(s)):
        s[i] = max(s[i], s[i - 1] - p.seg_step)
    for i in range(len(s) - 2, -1, -1):
        s[i] = max(s[i], s[i + 1] - p.seg_step)
    return dict(zip(ids, s))


def _borrowable(chunks, duration, limit):
    """Per chunk (fitting unit): silence it may use before and after its slot. A gap between two chunks is split in half
    so neighbours can't collide; the gaps before the first and after the last chunk belong to them."""
    before, after = [], []
    for i, c in enumerate(chunks):
        gap_before = c["start"] - (chunks[i - 1]["end"] if i > 0 else 0.0)
        gap_after = (chunks[i + 1]["start"] if i + 1 < len(chunks) else duration) - c["end"]
        before.append(min(limit, max(gap_before / (2 if i > 0 else 1), 0.0)))
        after.append(min(limit, max(gap_after / (2 if i + 1 < len(chunks) else 1), 0.0)))
    return before, after


def _compress_room(q, p: FitParams):
    """How much one pause of q seconds can lose: down to q / compress_factor, at most compress_max_cut."""
    return min(p.compress_max_cut, q * (1 - 1 / max(p.compress_factor, 1.0)))


def _compress(pauses, need, p: FitParams):
    """Take up to `need` seconds out of the pauses, proportionally to each one's room."""
    room = [_compress_room(q, p) for q in pauses]
    total = sum(room)
    if total <= 0:
        return pauses
    take = min(need, total)
    return [q - take * r / total for q, r in zip(pauses, room)]


def _stretch(pauses, need, p: FitParams):
    """Add `need` seconds to the pauses, each growing by k * q**stretch_power (capped at
    stretch_max_pause). Returns (new pauses, k); k is None when there was nothing to stretch."""
    if not pauses or need <= 0:
        return pauses, None
    caps = [max(q, p.stretch_max_pause) for q in pauses]
    if sum(c - q for c, q in zip(caps, pauses)) <= need:
        return caps, None  # every pause at its cap; the rest becomes end padding
    w = [q**p.stretch_power for q in pauses]

    def added(k):
        return sum(min(k * wi, c - q) for wi, c, q in zip(w, caps, pauses))

    hi = 1.0
    for _ in range(60):
        if added(hi) >= need:
            break
        hi *= 2
    lo = 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if added(mid) < need:
            lo = mid
        else:
            hi = mid
    return [q + min(hi * wi, c - q) for wi, c, q in zip(w, caps, pauses)], hi


def _join(speech, pauses, sr):
    parts = []
    for i, s in enumerate(speech):
        parts.append(s)
        if i < len(pauses):
            parts.append(np.zeros(int(round(pauses[i] * sr)), dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def _atempo_chain(tempo):
    """ffmpeg filter for `tempo`, chained so every atempo stage stays within 0.5-2.0."""
    stages = []
    while tempo > 2.0:
        stages.append(2.0)
        tempo /= 2.0
    while tempo < 0.5:
        stages.append(0.5)
        tempo /= 0.5
    stages.append(tempo)
    return ",".join(f"atempo={s:.6f}" for s in stages)


def _level(x, sr):
    """Speech level: 95th percentile of 20 ms frame RMS."""
    hop = int(sr * 0.02)
    n = len(x) // hop
    if n == 0:
        return 0.0
    return float(np.percentile(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)), 95))


def _runs(mask):
    """[start, end) indices of each consecutive True stretch."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def _ffmpeg_pcm(ffmpeg_bin, x, sr_in, sr_out, filters=None):
    """Run mono float audio through ffmpeg (resample and/or filter) via pipes."""
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    cmd = [ffmpeg_bin, "-v", "error", "-f", "s16le", "-ar", str(sr_in), "-ac", "1", "-i", "pipe:0"]
    if filters:
        cmd += ["-filter:a", filters]
    cmd += ["-f", "s16le", "-ar", str(sr_out), "-ac", "1", "pipe:1"]
    out = subprocess.run(cmd, input=pcm, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<i2").astype(np.float32) / 32768


def _decode(ffmpeg_bin, path, sr, channels):
    """Decode any audio file to float (n, channels) at `sr`."""
    out = subprocess.run(
        [ffmpeg_bin, "-v", "error", "-i", str(path), "-f", "s16le", "-ar", str(sr), "-ac", str(channels), "pipe:1"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(out, dtype="<i2").astype(np.float32).reshape(-1, channels) / 32768


def _read_wav(path: Path):
    """16-bit PCM wav -> (mono float32 samples, sample rate)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16-bit PCM, got {8 * w.getsampwidth()}-bit")
        sr, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def _write_wav(path: Path, x, sr):
    """Float audio, shape (n,) or (n, channels) -> 16-bit PCM wav."""
    x = np.asarray(x)
    ch = 1 if x.ndim == 1 else x.shape[1]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
