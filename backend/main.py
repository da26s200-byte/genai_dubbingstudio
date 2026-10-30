import copy
import json
import mimetypes
import re
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from fastapi import Body, FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from mel_band_roformer import DEFAULT_MODEL, ensure_model_assets, get_model_from_config
from mel_band_roformer.attend import Attend, FlashAttentionConfig
from mel_band_roformer.inference import SafeLoaderWithTuple
from ml_collections import ConfigDict

try:
    from . import asr, diarization, dubbing, gender, studio, translate, tts
except ImportError:
    import asr
    import diarization
    import dubbing
    import gender
    import studio
    import translate
    import tts

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
STORAGE_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEPARATOR_MODEL = DEFAULT_MODEL  # melband-roformer-kim-vocals
# second pass on the vocals stem: kim files cheering, laughter and part of the clapping under vocals, so they'd
# be replaced by the dub; this model pulls that crowd sound out of the vocals and it goes back into bg_noise
CROWD_MODEL = "roformer-model-mel-roformer-crowd-aufr33-viperx"
CROWD_SEPARATION = True  # False: vocals.wav is kim's output as is (A/B tests)
CROWD_OVERLAP = 2  # windows averaged per sample; its config says 4, which doubles the pass for little gain (kim uses 2)
SEPARATOR_BATCH_SIZE = 4  # 8 s chunks processed per forward pass (keeps peak VRAM < 5 GB)

# TF32 for float32 matrix multiplies: faster on Ampere and newer GPUs, with a negligible effect on
# the output. Convolutions already use it by default.
torch.set_float32_matmul_precision("high")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load Mel-Band RoFormer in the background, so the first upload doesn't pay for it and the server is up at once
    threading.Thread(target=_warm_up_separator, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Job records are replaced, never changed in place, so /status can serialise one while a step's
# background thread moves on.
jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()

# Statuses while a step runs in the background; a job in one of these can't start another step
RUNNING = {
    "uploaded", "trimming", "extracting_audio", "separating", "diarizing", "chunking", "transcribing",
    "translating", "synthesizing", "dubbing",
}

_separators: dict[str, tuple[torch.nn.Module, ConfigDict]] = {}
_separator_lock = threading.Lock()  # a request arriving during the warm-up waits for it, not a second load


def get_separator(name: str = SEPARATOR_MODEL) -> tuple[torch.nn.Module, ConfigDict]:
    """(model, config) for a Mel-Band RoFormer checkpoint (SEPARATOR_MODEL or CROWD_MODEL), loaded once onto
    DEVICE with SDPA flash attention enabled on all modern GPUs."""
    with _separator_lock:
        if name not in _separators:
            ckpt_path, cfg_path = ensure_model_assets(name, models_dir=MODELS_DIR, download_missing=False)
            with open(cfg_path) as f:
                config = ConfigDict(yaml.load(f, Loader=SafeLoaderWithTuple))
            config.model.flash_attn = True
            if name == CROWD_MODEL:
                config.inference.num_overlap = CROWD_OVERLAP
            model = get_model_from_config("mel_band_roformer", config)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            # mel_band_roformer.attend only enables flash_sdp on sm_80 (A100); enable all SDPA backends
            # so Ada/Blackwell/Ampere GPUs use hardware FlashAttention-2.
            if DEVICE == "cuda":
                for m in model.modules():
                    if isinstance(m, Attend) and m.flash:
                        m.cuda_config = FlashAttentionConfig(True, True, True)
            # under bf16 autocast the mask estimators return bf16, and the model's torch.view_as_complex
            # has no bf16 kernel; cast their output to float32 so the mask/iSTFT tail runs in full precision.
            for est in model.mask_estimators:
                est.register_forward_hook(lambda _m, _inp, out: out.float())
            model = model.to(DEVICE).eval()
            _separators[name] = (model, config)
        return _separators[name]


def _demix(model: torch.nn.Module, config: ConfigDict, mix: torch.Tensor) -> torch.Tensor:
    """Batched overlap-add inference for Mel-Band RoFormer on stereo float32 `mix` of shape (2, T).
    Returns the model's first stem (vocals for kim, crowd for the crowd model) of shape (2, T) on CPU."""
    C = getattr(config.inference, "chunk_size", None) or getattr(getattr(config, "audio", None), "chunk_size", 352800)
    N = config.inference.num_overlap
    step = C // N
    fade_size = C // 10
    border = C - step

    orig_len = mix.shape[1]
    padded_border = orig_len > 2 * border and border > 0
    if padded_border:
        mix = F.pad(mix, (border, border), mode="reflect")

    total_length = mix.shape[1]
    offsets = list(range(0, total_length, step))

    fadein = torch.linspace(0, 1, fade_size, device=DEVICE)
    fadeout = torch.linspace(1, 0, fade_size, device=DEVICE)
    base_win = torch.ones(C, device=DEVICE)
    base_win[:fade_size] *= fadein
    base_win[-fade_size:] *= fadeout

    use_amp = DEVICE == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.inference_mode(), torch.amp.autocast(DEVICE, dtype=amp_dtype, enabled=use_amp):
        mix_dev = mix.to(DEVICE)
        result = torch.zeros((2, total_length), dtype=torch.float32, device=DEVICE)
        counter = torch.zeros(total_length, dtype=torch.float32, device=DEVICE)

        for b_start in range(0, len(offsets), SEPARATOR_BATCH_SIZE):
            batch_offsets = offsets[b_start : b_start + SEPARATOR_BATCH_SIZE]
            parts, lengths = [], []
            for i in batch_offsets:
                part = mix_dev[:, i : i + C]
                length = part.shape[-1]
                if length < C:
                    if length > C // 2 + 1:
                        part = F.pad(part, (0, C - length), mode="reflect")
                    else:
                        part = F.pad(part, (0, C - length), mode="constant", value=0)
                parts.append(part)
                lengths.append(length)

            preds = model(torch.stack(parts, dim=0)).float()
            if preds.ndim == 4:  # multi-stem checkpoints return (B, S, C, T)
                preds = preds[:, 0]

            for idx, (i, length) in enumerate(zip(batch_offsets, lengths)):
                win = base_win
                if i == 0 or i + C >= total_length:
                    win = base_win.clone()
                    if i == 0:
                        win[:fade_size] = 1.0
                    if i + C >= total_length:
                        win[-fade_size:] = 1.0
                w = win[:length]
                result[:, i : i + length] += preds[idx, :, :length] * w
                counter[i : i + length] += w

        vocals = (result / counter.clamp(min=1e-8)).cpu()
        if padded_border:
            vocals = vocals[:, border : border + orig_len]
        return torch.nan_to_num(vocals, nan=0.0)


def _warm_up_separator():
    """Load Mel-Band RoFormer (and the crowd model) and run each once on one window of noise, so the model
    load, CUDA initialisation and first-use kernel setup are done before the first video."""
    start = time.perf_counter()
    try:
        for name in [SEPARATOR_MODEL] + ([CROWD_MODEL] if CROWD_SEPARATION else []):
            model, config = get_separator(name)
            sr = getattr(config.model, "sample_rate", 44100)
            _demix(model, config, torch.randn(2, sr * 8) * 0.05)
        print(f"Mel-Band RoFormer warm-up done in {time.perf_counter() - start:.1f}s", flush=True)
    except Exception as exc:  # not fatal: the first request then loads it as before
        print(f"Mel-Band RoFormer warm-up failed: {exc}", flush=True)


def job_dir(job_id: str) -> Path:
    return STORAGE_DIR / job_id


def _update(job_id: str, /, **fields):
    """Replace the job record with a copy that has `fields` set. `job_id` is positional-only, so the
    record's own "job_id" field can be among `fields`."""
    with _jobs_lock:
        jobs[job_id] = {**jobs.get(job_id, {}), **fields}


def _claim(job_id: str, status: str) -> bool:
    """Set the job to `status` unless a step is already running. Returns whether it was set."""
    with _jobs_lock:
        record = jobs.get(job_id, {})
        if record.get("status") in RUNNING:
            return False
        jobs[job_id] = {**{k: v for k, v in record.items() if k != "error"}, "status": status}
        return True


def _start(job_id: str, step, *args):
    """Run a step in a background thread; the UI follows it by polling /status."""

    def run():
        try:
            step(job_id, *args)
        except Exception as exc:
            _update(job_id, status="error", error=str(exc))

    threading.Thread(target=run, daemon=True).start()


def _progress(job_id: str, chunks: list[dict], field: str, done):
    """Callback for a stage: publishes a snapshot of the chunks and how many are `done`."""

    def report():
        _update(job_id, chunks=copy.deepcopy(chunks), **{field: sum(1 for c in chunks if done(c))})

    return report


@app.get("/languages")
async def languages():
    return {
        "asr": [{"code": code, "name": name} for code, name in asr.LANGUAGES.items()],
        "translation": [{"code": code, "name": name} for code, name in translate.LANGUAGES.items()],
    }


@app.get("/tts-options")
async def tts_options():
    return tts.options()


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    language: str = Form(...),
    target_language: str = Form(...),
    range_start: float | None = Form(None),
    range_end: float | None = Form(None),
):
    """Step 1: (trim to the chosen portion,) separation, diarization, chunking and ASR, in the background.
    Returns at once; /status shows the progress. Stops at status "transcribed" with a checkpoint saved;
    POST /translate is the next step."""
    if language not in asr.LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported language: {language}")
    if target_language not in translate.LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported target language: {target_language}")
    portion = None
    if range_start is not None or range_end is not None:
        start = max(range_start or 0.0, 0.0)
        if range_end is not None and range_end <= start:
            raise HTTPException(status_code=400, detail="the portion's end must be after its start")
        portion = [round(start, 3), None if range_end is None else round(range_end, 3)]
    try:
        # fail before the slow stages if a key is missing
        asr.api_key("asr")
        asr.api_key("translate")
        asr.api_key("tts")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    job_id = uuid.uuid4().hex
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)

    # a trimmed upload is kept as original.*; input.* is always the video the pipeline works on
    suffix = Path(file.filename).suffix or ".mp4"
    upload_path = jdir / f"{'original' if portion else 'input'}{suffix}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    _update(
        job_id,
        status="uploaded",
        job_id=job_id,
        language=language,
        target_language=target_language,
        range=portion,
    )
    _start(job_id, process_source, upload_path, jdir, language, target_language, portion)
    return jobs[job_id]


@app.post("/translate/{job_id}")
def translate_job(job_id: str):
    """Step 2: machine translation of every transcribed chunk, in the background. Stops at status
    "translated"; POST /continue is the next step. A job that is already translated is returned as it is."""
    jdir, meta = _load_job(job_id)
    if meta.get("translated"):
        return jobs[job_id]
    if not _claim(job_id, "translating"):
        raise HTTPException(status_code=409, detail="a step is already running for this job")
    _start(job_id, process_translate, jdir, meta)
    return jobs[job_id]


@app.post("/continue/{job_id}")
def continue_job(job_id: str, body: dict = Body(default={})):
    """Step 3: TTS and dubbing with the chosen voices, in the background (translating first if step 2
    hasn't run). Body: {"voices": {"<speaker>": "<voice>", ...}}. Speakers left out get a voice
    automatically. Can be called again with other voices: only TTS and dubbing re-run."""
    jdir, meta = _load_job(job_id)

    voices = {}
    for speaker, voice in (body.get("voices") or {}).items():
        if voice:
            if voice not in tts.ALL_VOICES:
                raise HTTPException(status_code=400, detail=f"unknown voice: {voice}")
            voices[int(speaker)] = voice

    if not _claim(job_id, "synthesizing" if meta.get("translated") else "translating"):
        raise HTTPException(status_code=409, detail="a step is already running for this job")
    _start(job_id, process_dub, jdir, meta, voices)
    return jobs[job_id]


@app.get("/checkpoints")
def checkpoints():
    """Jobs with a checkpoint (transcribed or further) on disk, newest first."""
    out = []
    for d in sorted(STORAGE_DIR.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        meta_path = d / "meta.json"
        if not (JOB_ID.match(d.name) and meta_path.exists() and (d / "chunks.json").exists()):
            continue
        meta = json.loads(meta_path.read_text())
        out.append(
            {
                "job_id": d.name,
                "modified": datetime.fromtimestamp(d.stat().st_mtime).isoformat(timespec="seconds"),
                "language": meta["language"],
                "target_language": meta["target_language"],
                "range": meta.get("range"),
                "stage": _stage(d, meta),
                "chunks": len(json.loads((d / "chunks.json").read_text())),
            }
        )
    return out[:30]


@app.get("/checkpoint/{job_id}")
def load_checkpoint(job_id: str):
    """A job's state: from memory while a step is running, otherwise rebuilt from its checkpoint on disk
    (status = the last finished stage: transcribed, translated or done)."""
    jdir, meta = _load_job(job_id)
    if jobs[job_id].get("status") not in RUNNING:
        record = _record(job_id, jdir, meta, _load_chunks(jdir))
        _update(job_id, **record, status=record["stage"])
    return jobs[job_id]


def _load_chunks(jdir: Path) -> list[dict]:
    return json.loads((jdir / "chunks.json").read_text())


def _load_job(job_id: str):
    """A transcribed job's folder and meta.json. Puts the job back in memory after a restart."""
    jdir = job_dir(job_id)
    meta_path = jdir / "meta.json"
    if not JOB_ID.match(job_id) or not meta_path.exists() or not (jdir / "chunks.json").exists():
        raise HTTPException(status_code=404, detail="no transcribed job with this id")
    meta = json.loads(meta_path.read_text())
    if job_id not in jobs:
        record = _record(job_id, jdir, meta, _load_chunks(jdir))
        _update(job_id, **record, status=record["stage"])
    return jdir, meta


def _stage(jdir: Path, meta: dict) -> str:
    """The last finished step: transcribed, translated, or done (dubbed)."""
    if not meta.get("translated"):
        return "transcribed"
    return "done" if (jdir / "dubbed_audio.wav").exists() else "translated"


def _speakers(chunks, genders=None):
    """Per speaker: chunk count, seconds of speech, the longest chunk as a sample to listen to, and the
    detected gender ("female", "male", "unknown"; None for jobs from before gender detection)."""
    genders = genders or {}
    out = {}
    for c in chunks:
        s = out.setdefault(c["speaker"], {"speaker": c["speaker"], "chunks": 0, "seconds": 0.0, "sample": c})
        s["chunks"] += 1
        s["seconds"] += c["end"] - c["start"]
        if c["end"] - c["start"] > s["sample"]["end"] - s["sample"]["start"]:
            s["sample"] = c
    return [
        {
            "speaker": s["speaker"],
            "chunks": s["chunks"],
            "seconds": round(s["seconds"], 1),
            "sample_start": s["sample"]["start"],
            "sample_end": s["sample"]["end"],
            "sample_text": s["sample"].get("text"),
            "gender": genders.get(s["speaker"], {}).get("gender"),
            "gender_confidence": genders.get(s["speaker"], {}).get("confidence"),
        }
        for s in sorted(out.values(), key=lambda s: s["speaker"])
    ]


def _urls(job_id):
    return {
        "input_url": f"/download/{job_id}/input",
        "vocals_url": f"/download/{job_id}/vocals",
        "bg_noise_url": f"/download/{job_id}/bg_noise",
        "diarization_url": f"/download/{job_id}/diarization",
        "chunks_url": f"/download/{job_id}/chunks",
        "pauses_url": f"/download/{job_id}/pauses",
    }


def _record(job_id: str, jdir: Path, meta: dict, chunks: list[dict]) -> dict:
    """The job state after a finished step, or loaded from its checkpoint."""
    speakers = sorted({c["speaker"] for c in chunks})
    record = {
        "job_id": job_id,
        "stage": _stage(jdir, meta),
        "language": meta["language"],
        "target_language": meta["target_language"],
        "range": meta.get("range"),
        **meta["source"],
        "speakers": _speakers(chunks, gender.load_details(jdir)),
        "suggested_voices": tts.suggest_voices(jdir, speakers, meta["target_language"]),
        **_urls(job_id),
        "chunks": copy.deepcopy(chunks),
    }
    tr = meta.get("translation")
    if tr:
        record.update(
            translation_seconds=tr.get("seconds"),
            translation_failed=tr["failed"],
            translation_requests=tr["requests"],
            translation_rate_limits=tr["rate_limits"],
        )
    if record["stage"] == "done":
        record.update(
            dubbed_audio_url=f"/download/{job_id}/dubbed_audio",
            dubbed_vocals_url=f"/download/{job_id}/dubbed_vocals",
            dubbed_video_url=f"/download/{job_id}/dubbed_video",
        )
    return record


def _trim(src: Path, dst: Path, start: float, end: float | None):
    """Cut [start, end] out of the upload. Re-encoded, so the cut is exact rather than on a keyframe."""
    cmd = [FFMPEG_BIN, "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src)]
    if end is not None:
        cmd += ["-t", f"{end - start:.3f}"]
    cmd += [
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def extract_audio(video_path: Path, jdir: Path) -> Path:
    """The video's audio as audio.wav, stereo 44.1 kHz."""
    audio_path = jdir / "audio.wav"
    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-i",
            str(video_path),
            "-ac",
            "2",
            "-ar",
            "44100",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )
    return audio_path


def separate(audio_path: Path, jdir: Path) -> Path:
    """Mel-Band RoFormer: vocals.wav, and bg_noise.wav as (audio - vocals). With CROWD_SEPARATION, the crowd
    model then splits kim's vocals: its crowd stem (crowd.wav) is taken out of vocals.wav and so stays in
    bg_noise.wav. Returns the vocals path."""
    model, config = get_separator()
    mix_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if mix_np.shape[1] == 1:
        mix_np = np.repeat(mix_np, 2, axis=1)
    elif mix_np.shape[1] > 2:
        mix_np = mix_np[:, :2]

    mix = torch.from_numpy(mix_np.T)
    vocals = _demix(model, config, mix)
    if CROWD_SEPARATION:
        crowd_model, crowd_config = get_separator(CROWD_MODEL)
        crowd = _demix(crowd_model, crowd_config, vocals)
        vocals = vocals - crowd
        sf.write(str(jdir / "crowd.wav"), crowd.numpy().T, sr, subtype="PCM_16")
    vocals = vocals.numpy().T
    bg = mix_np - vocals

    vocals_path = jdir / "vocals.wav"
    bg_path = jdir / "bg_noise.wav"
    sf.write(str(vocals_path), vocals, sr, subtype="PCM_16")
    sf.write(str(bg_path), bg, sr, subtype="PCM_16")
    return vocals_path


def process_source(job_id: str, upload_path: Path, jdir: Path, language: str, target_language: str, portion):
    """Step 1: trim to the portion (if any), extract audio, separate, diarize, chunk, transcribe.
    Saves the checkpoint (meta.json + chunks.json) that steps 2 and 3 start from."""
    video_path = upload_path
    if portion:
        _update(job_id, status="trimming")
        video_path = jdir / "input.mp4"
        _trim(upload_path, video_path, *portion)

    _update(job_id, status="extracting_audio", input_url=f"/download/{job_id}/input")

    audio_path = extract_audio(video_path, jdir)

    _update(job_id, status="separating")

    start = time.perf_counter()
    vocals_path = separate(audio_path, jdir)
    elapsed = time.perf_counter() - start

    _update(job_id, status="diarizing")

    start = time.perf_counter()
    turns = diarization.diarize_vocals(jdir, vocals_path, FFMPEG_BIN)

    _update(job_id, status="chunking")

    chunks = diarization.make_chunks(jdir, turns)
    diarization_elapsed = time.perf_counter() - start

    # the segments appear in the UI now, and fill with text as ASR returns each one
    _update(job_id, status="transcribing", chunks=copy.deepcopy(chunks), asr_done=0, asr_total=len(chunks))

    start = time.perf_counter()
    asr_failed = asr.transcribe_chunks(
        jdir, chunks, language,
        progress=_progress(job_id, chunks, "asr_done", lambda c: c.get("text") is not None or c.get("error")),
    )
    (jdir / "chunks_asr_raw.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    try:  # the short segments first, so each keeps its own punctuated text after the merge
        asr.punctuate_chunks(jdir, chunks, language)
    except Exception:  # no OpenRouter key or a failed request: the transcripts stay as they are
        pass
    chunks = asr.merge_chunks(chunks)
    (jdir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    asr_failed = sum(1 for c in chunks if c.get("error"))
    asr_elapsed = time.perf_counter() - start

    meta = {
        "language": language,
        "target_language": target_language,
        "video": video_path.name,
        "range": portion,
        "translated": False,
        "source": {
            "elapsed_seconds": round(elapsed, 2),
            "diarization_seconds": round(diarization_elapsed, 2),
            "asr_seconds": round(asr_elapsed, 2),
            "asr_failed": asr_failed,
            "num_speakers": len({t[0] for t in turns}),
        },
    }
    (jdir / "meta.json").write_text(json.dumps(meta, indent=2))

    _update(job_id, **_record(job_id, jdir, meta, chunks), status="transcribed")


def process_translate(job_id: str, jdir: Path, meta: dict, chunks: list[dict] | None = None):
    """Step 2: translate every transcribed chunk, publishing each batch as it returns."""
    if chunks is None:
        chunks = _load_chunks(jdir)
    _update(
        job_id,
        status="translating",
        chunks=copy.deepcopy(chunks),
        translate_done=0,
        translate_total=sum(1 for c in chunks if c.get("text")),
    )

    start = time.perf_counter()
    tr = translate.translate_chunks(
        jdir, chunks, meta["language"], meta["target_language"],
        progress=_progress(
            job_id, chunks, "translate_done", lambda c: c.get("translation") is not None or c.get("translation_error")
        ),
    )
    elapsed = time.perf_counter() - start

    meta["translated"] = True
    meta["translation"] = {k: tr[k] for k in ("failed", "requests", "rate_limits")}
    meta["translation"]["seconds"] = round(elapsed, 2)
    (jdir / "meta.json").write_text(json.dumps(meta, indent=2))

    _update(job_id, **_record(job_id, jdir, meta, chunks), status="translated")
    return chunks


def process_dub(job_id: str, jdir: Path, meta: dict, voices: dict):
    """Step 3: synthesize with the chosen voices, publishing each chunk as it's done, then fit and mix the
    dub. Translates first if step 2 hasn't run."""
    chunks = _load_chunks(jdir)
    if not meta.get("translated"):
        process_translate(job_id, jdir, meta, chunks)

    _update(job_id, status="synthesizing", tts_done=0, tts_total=sum(1 for c in chunks if c.get("translation")))

    start = time.perf_counter()
    speech = tts.synthesize_chunks(
        jdir, chunks, meta["target_language"], voices,
        progress=_progress(job_id, chunks, "tts_done", lambda c: c.get("tts_file") or c.get("tts_error")),
    )
    tts_elapsed = time.perf_counter() - start

    _update(job_id, status="dubbing")

    start = time.perf_counter()
    dub = dubbing.build_dub(jdir, chunks, jdir / meta["video"], FFMPEG_BIN)
    dub_elapsed = time.perf_counter() - start

    _update(
        job_id,
        **_record(job_id, jdir, meta, chunks),
        status="done",
        tts_seconds=round(tts_elapsed, 2),
        tts_failed=speech["failed"],
        tts_voices=speech["voices"],
        dub_seconds=round(dub_elapsed, 2),
        dub=dub,
    )


@app.get("/status/{job_id}")
async def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="job not found")
    return jobs[job_id]


@app.get("/download/{job_id}/{stem}")
async def download(job_id: str, stem: str):
    if stem == "input":  # the video the pipeline works on (the trimmed portion if one was chosen)
        path = next(job_dir(job_id).glob("input.*"), None)
        if path is None:
            raise HTTPException(status_code=404, detail="file not found")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type, filename=path.name)
    if stem in ("vocals", "bg_noise", "dubbed_audio", "dubbed_vocals"):
        filename, media_type = f"{stem}.wav", "audio/wav"
    elif stem == "dubbed_video":
        filename, media_type = "dubbed.mp4", "video/mp4"
    elif stem == "lipsynced_video":
        filename, media_type = "lipsynced.mp4", "video/mp4"
    elif stem in ("diarization", "chunks", "pauses"):
        filename, media_type = f"{stem}.json", "application/json"
    else:
        raise HTTPException(status_code=400, detail="invalid stem")
    path = job_dir(job_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type=media_type, filename=filename)


@app.get("/download/{job_id}/tts/{chunk_id}")
async def download_tts(job_id: str, chunk_id: int):
    path = job_dir(job_id) / "tts" / f"{chunk_id:04d}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


# --- Debug: re-fit the dub of a finished job with other FitParams, from the stored TTS clips (no API calls) ---

JOB_ID = re.compile(r"^[0-9a-f]{32}$")
DEBUG_FILES = {"dubbed_audio.wav", "dubbed_vocals.wav", "dubbed.mp4", "fit.json", "params.json"}


def _debug_job_dir(job_id: str) -> Path:
    jdir = job_dir(job_id)
    if not JOB_ID.match(job_id) or not (jdir / "chunks.json").exists() or not (jdir / "tts").is_dir():
        raise HTTPException(status_code=404, detail="no finished run with TTS for this job")
    return jdir


@app.get("/debug/jobs")
def debug_jobs():
    """Finished runs that have stored TTS clips, newest first."""
    runs = []
    for d in sorted(STORAGE_DIR.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        if JOB_ID.match(d.name) and (d / "chunks.json").exists() and (d / "tts").is_dir():
            runs.append(
                {
                    "job_id": d.name,
                    "modified": datetime.fromtimestamp(d.stat().st_mtime).isoformat(timespec="seconds"),
                    "chunks": len(json.loads((d / "chunks.json").read_text())),
                }
            )
    return runs[:20]


@app.get("/debug/job/{job_id}")
def debug_job(job_id: str):
    """State of a run: its chunks (with the pipeline's fit), default and last-used debug params."""
    jdir = _debug_job_dir(job_id)
    debug_dir = jdir / "debug"
    last = debug_dir / "params.json"
    return {
        "job_id": job_id,
        "chunks": json.loads((jdir / "chunks.json").read_text()),
        "defaults": asdict(dubbing.FitParams()),
        "presets": {name: asdict(dubbing.params_from(values)) for name, values in dubbing.PRESETS.items()},
        "last_params": json.loads(last.read_text()) if last.exists() else None,
        "input_url": f"/download/{job_id}/input",
        "dubbed_audio_url": f"/download/{job_id}/dubbed_audio" if (jdir / "dubbed_audio.wav").exists() else None,
        "debug_audio_url": (
            f"/debug/file/{job_id}/dubbed_audio.wav" if (debug_dir / "dubbed_audio.wav").exists() else None
        ),
    }


@app.post("/debug/refit/{job_id}")
def debug_refit(job_id: str, body: dict = Body(default={})):
    """Re-run only the dubbing stage with the given params. Outputs go to <job>/debug/; the run's own
    outputs and chunks.json are left as they are."""
    jdir = _debug_job_dir(job_id)
    params = dubbing.params_from(body.get("params"))
    chunks = json.loads((jdir / "chunks.json").read_text())
    video = next(jdir.glob("input.*"), None)
    write_video = bool(body.get("write_video")) and video is not None

    start = time.perf_counter()
    stats = dubbing.build_dub(
        jdir, chunks, video, FFMPEG_BIN, params, out_dir=jdir / "debug", write_video=write_video, write_chunks=False
    )
    elapsed = time.perf_counter() - start

    debug_dir = jdir / "debug"
    (debug_dir / "params.json").write_text(json.dumps(asdict(params), indent=2))
    fits = [{"id": c["id"], "dub": c.get("dub"), "dub_error": c.get("dub_error")} for c in chunks]
    (debug_dir / "fit.json").write_text(json.dumps({"stats": stats, "chunks": fits}, indent=2))

    t = int(time.time())
    return {
        "stats": stats,
        "seconds": round(elapsed, 2),
        "chunks": chunks,
        "dubbed_audio_url": f"/debug/file/{job_id}/dubbed_audio.wav?t={t}",
        "dubbed_video_url": f"/debug/file/{job_id}/dubbed.mp4?t={t}" if write_video else None,
    }


@app.get("/debug/file/{job_id}/{name}")
def debug_file(job_id: str, name: str):
    path = _debug_job_dir(job_id) / "debug" / name
    if name not in DEBUG_FILES or not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type=mimetypes.guess_type(name)[0] or "application/octet-stream", filename=name)


# --- Studio flow (/v2): upload → diarize, then ASR on request, with past runs (see pipeline_final.md) ---

studio.configure(STORAGE_DIR, FFMPEG_BIN, trim=_trim, extract_audio=extract_audio, separate=separate)
app.include_router(studio.router)


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent.parent / "ui", html=True), name="ui")
