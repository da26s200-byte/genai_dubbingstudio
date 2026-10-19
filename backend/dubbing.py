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
    min_gap: float = 0.05  # silent stretches at least this long are pauses, including gaps between words
    compress_factor: float = 4.0  # a pause can shrink to 1/compress_factor of its length ...
    compress_max_cut: float = 0.3  # ... but loses at most this many seconds
    borrow_max: float = 1.0  # a chunk may run at most this far into the silence after / before its slot
    speed_quantile: float = 1.0  # global speed = this quantile of the speeds chunks need (1.0 = the highest)
    max_speed: float = 2.0  # cap on the global and per-chunk speed-up; beyond it the clip is cut
    stretch_power: float = 2.0  # pauses in short clips grow by k * p**stretch_power (quadratic)
    stretch_max_pause: float = 1.5  # stretching never takes a pause beyond this


def params_from(values: dict | None) -> FitParams:
    """FitParams from a (partial) dict; unknown keys are ignored."""
    merged = asdict(FitParams())
    for k, v in (values or {}).items():
        if k in merged and v is not None and v != "":
            merged[k] = float(v)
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
    bg_noise and (optionally) mux dubbed.mp4. Makes no API requests, so it can be re-run with other params.
    Sets chunk["dub"] (fit details) or chunk["dub_error"]. Outputs go to out_dir (default: jdir)."""
    p = params or FitParams()
    out_dir = out_dir or jdir
    out_dir.mkdir(exist_ok=True)
    dub_dir = out_dir / "dub"
    dub_dir.mkdir(exist_ok=True)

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

    # 2. silence each chunk may borrow: half of each neighbouring gap, at most borrow_max
    before, after = _borrowable(chunks, duration, p.borrow_max)

    # 3. one global speed: the speed each chunk needs after compressing pauses and borrowing silence
    needed = {}
    for i, c in enumerate(chunks):
        clip = clips.get(c["id"])
        if clip:
            window = (c["end"] - c["start"]) + before[i] + after[i]
            needed[c["id"]] = (clip["length"] - clip["compressible"]) / window if window > 0 else p.max_speed
    speed = 1.0
    if needed:
        q = min(max(p.speed_quantile, 0.0), 1.0)
        speed = min(max(float(np.quantile(list(needed.values()), q)), 1.0), p.max_speed)

    # 4. render each clip at that speed, then place it on the timeline
    track = np.zeros(int(math.ceil(duration * DUB_SR)) + 1, dtype=np.float32)
    for i, c in enumerate(chunks):
        clip = clips.get(c["id"])
        if not clip:
            continue
        slot = float(c["end"] - c["start"])
        try:
            y, info = _render(clip, slot, before[i], after[i], speed, p, ffmpeg_bin)
        except Exception as exc:
            c["dub_error"] = str(exc)
            continue

        a, b = int(c["start"] * orig_sr), int(c["end"] * orig_sr)
        gain = 1.0
        if _level(y, DUB_SR) > 0:
            gain = float(np.clip(_level(orig[a:b], orig_sr) / _level(y, DUB_SR), *GAIN_RANGE))
        y = y * gain

        _write_wav(dub_dir / f"{c['id']:04d}.wav", y, DUB_SR)
        at = max(int(round((float(c["start"]) - info["borrowed_before"]) * DUB_SR)), 0)
        n = min(len(y), len(track) - at)
        track[at : at + n] += y[:n]
        c["dub"] = {**info, "needed_speed": round(float(needed[c["id"]]), 3), "gain": round(gain, 3)}

    # 5. 24 kHz mono -> 44.1 kHz stereo, mix with the background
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

    if write_video and video_path:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-i", str(video_path), "-i", str(out_dir / "dubbed_audio.wav"),
                "-map", "0:v:0", "-map", "0:a:0?", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-metadata:s:a:0", "title=Original", "-metadata:s:a:1", "title=Translated",
                "-disposition:a:0", "default", "-disposition:a:1", "0",
                "-movflags", "+faststart",
                str(out_dir / "dubbed.mp4"),
            ],
            check=True,
            capture_output=True,
        )

    if write_chunks:
        (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))

    fits = [c["dub"] for c in chunks if c.get("dub")]
    return {
        "global_speed": round(speed, 3),
        "fitted": len(fits),
        "failed": sum(1 for c in chunks if c.get("dub_error")),
        "max_speed_used": max((d["speed"] for d in fits), default=None),
        "borrowed": sum(1 for d in fits if d["borrowed_before"] or d["borrowed_after"]),
        "padded": sum(1 for d in fits if d["end_pad"] > 0.05),
        "cut": sum(1 for d in fits if d["cut"] > 0),
        "params": asdict(p),
    }


def _analyse(x, sr, p: FitParams):
    """Trim edge silence and split at pauses. Returns speech pieces (len(pauses) + 1 of them), pause
    lengths in seconds, total length after trimming, and how much the pauses could be compressed."""
    raw = len(x) / sr
    hop = int(sr * FRAME_S)
    n = len(x) // hop
    empty = {"raw": raw, "speech": [], "pauses": [], "length": 0.0, "compressible": 0.0}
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
    return {"raw": raw, "speech": speech, "pauses": pauses, "length": length, "compressible": compressible}


def _render(clip, slot, before, after, speed, p: FitParams, ffmpeg_bin):
    """Fit one analysed clip into `slot` seconds at the global `speed`:
    too long -> compress pauses, then borrow silence after/before the slot, then (if the global speed was
    capped) speed this clip up further, up to max_speed, then cut.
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
    if len(y) / sr / speed > window + 1e-3:  # global speed was capped below what this clip needs
        clip_speed = min(len(y) / sr / window, p.max_speed)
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
        "edge_silence_trimmed": round(clip["raw"] - clip["length"], 3),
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


def _borrowable(chunks, duration, limit):
    """Per chunk: silence it may use before and after its slot. A gap between two chunks is split in half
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
