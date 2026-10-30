"""ASD lab: faces and Light-ASD speaking scores of one video, for the test page (asd_lab/index.html).

Run with the LatentSync venv, through run.sh (RAM cap, free GPU):
    asd_lab/run.sh <job dir>
Reads <job dir>/input.*, writes preview.mp4 (the video at 25 fps, which the page plays so frames line up with
the boxes), audio_16k.wav (the raw soundtrack, mono), result.json, and progress.json as it goes. Detection,
tracking, identities and scoring are the pre-pass's own (lipsync/prepass.py), so scores match the pipeline's;
deciding who is speaking is left to the page.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lipsync"))
from prepass import (  # noqa: E402
    FFMPEG, FPS, GPU_FRACTION, _ASD, detect, identities, load_insightface, patches_and_embeddings, probe, track,
)

SR = 16000


def ffmpeg(*args):
    r = subprocess.run([FFMPEG, "-v", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[-500:]}")


def main():
    job = Path(sys.argv[1])
    source = next(job.glob("input.*"))
    progress = job / "progress.json"
    t0 = time.perf_counter()

    def stage(name):
        progress.write_text(json.dumps({"stage": name, "elapsed_s": round(time.perf_counter() - t0, 1)}))

    try:
        torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
        times = {}

        stage("preparing video")
        s = time.perf_counter()
        video = job / "preview.mp4"
        ffmpeg("-i", str(source), "-vf", f"fps={FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
               str(video))
        ffmpeg("-i", str(source), "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(job / "audio_16k.wav"))
        _, audio = wavfile.read(job / "audio_16k.wav")
        w, h, _ = probe(video)
        times["prepare"] = time.perf_counter() - s

        stage("loading models")
        s = time.perf_counter()
        det_model, rec_model = load_insightface()
        asd = _ASD().cuda().eval()
        times["load"] = time.perf_counter() - s

        stage("detecting and tracking faces")
        s = time.perf_counter()
        shots, dets = detect(video, w, h, det_model)
        tracks = track(shots, dets)
        times["shots_faces"] = time.perf_counter() - s

        stage(f"cropping {len(tracks)} face tracks")
        s = time.perf_counter()
        patches_and_embeddings(video, w, h, tracks, rec_model)
        n_people = identities(tracks)
        times["patches_embeddings"] = time.perf_counter() - s

        stage(f"scoring {len(tracks)} face tracks (Light-ASD)")
        s = time.perf_counter()
        audio = np.pad(audio, (0, max(len(dets) * SR // FPS - len(audio), 0)))  # silence where the audio ends early
        for t in tracks:
            a, b = t["f0"] * SR // FPS, (t["f1"] + 1) * SR // FPS
            t["scores"] = asd.score(t["patches"], audio[a:b])
            t["smooth_scores"] = np.convolve(np.pad(t["scores"], 2, mode="edge"), np.ones(5) / 5, mode="valid")
            del t["patches"]
        times["asd"] = time.perf_counter() - s
        times["total"] = time.perf_counter() - t0

        result = {
            "fps": FPS, "frames": len(dets), "width": w, "height": h,
            "shots": [[a, b - 1] for a, b in shots],
            "people": n_people,
            "tracks": [{
                "id": t["id"], "shot": t["shot"], "person": t["person"], "f0": t["f0"], "f1": t["f1"],
                "height": round(t["height"], 1), "motion": round(t["motion"], 2),
                "static": t["static"], "eligible": t["eligible"],
                "boxes": np.round(t["boxes"]).astype(int).tolist(),
                "scores": np.round(t["scores"], 2).tolist(), "smooth": np.round(t["smooth_scores"], 2).tolist(),
            } for t in tracks],
            "times_s": {k: round(v, 1) for k, v in times.items()},
        }
        tmp = job / "result.json.tmp"
        tmp.write_text(json.dumps(result))
        tmp.rename(job / "result.json")
        stage("done")
    except Exception as e:
        progress.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        raise


if __name__ == "__main__":
    main()
