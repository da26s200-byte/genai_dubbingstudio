# Lip-sync plan (LatentSync 1.5 + Light-ASD)

Plan for adding lip-sync to the studio flow, after the dub. Nothing here is built yet.

- **Status:** phase 2 (the pre-pass) is built and tested, as of 2026-10-22: [lipsync/prepass.py](lipsync/prepass.py), run through [lipsync/run.sh](lipsync/run.sh) (`run.sh prepass <run dir>`). No app code has been changed.
- **Background:** the LatentSync benchmark of 2026-10-21 (setup and runs r1–r5) is in `/data1/pratyaymishra_data/latentsync/test/`.
- **Decisions already made:**
  - **1 GPU only.**
  - **Light-ASD + our diarization** decide whose face to sync.
  - **Sync only while the person is speaking.**
  - **No output enhancement for now.**
  - **RAM and VRAM must stay bounded,** whatever the video's length.

---

## Goal

Each person's mouth should move to their Hindi dub while they speak. Everything else in the frame stays untouched:
- off-screen speakers;
- people who are listening;
- frames with no face;
- the background.

## Overview

```
dubbed run ──► 1. pre-pass (find faces, decide who's talking) ──► plan.json
                     shots → faces → tracks → Light-ASD → match to diarization
           ──► 2. lip-sync worker (memory-capped subprocess)  ──► lipsync/clips/*.mp4
                     per speaking range: head crop → LatentSync → synced crop
           ──► 3. composite (ffmpeg)                          ──► lipsynced.mp4
```

Steps 1 and 2 both run in **one worker process using the LatentSync venv** (`latentsync/venv`: torch 2.7.1 + cu128). The two sub-steps run one after the other, never at the same time. Step 3 runs in the app.

The app's own venv (torch 2.11) never imports LatentSync. It only starts the worker and reads its output files. That keeps the two sets of dependencies apart, and lets the system put a memory cap on the worker alone.

---

## 1. Pre-pass: who is on screen, and who is talking

Input:
- `input.mp4`;
- `vocals_16k.wav`, the **original** separated vocals. The face-to-voice match must use the original audio, because the dub doesn't line up with anyone's lips;
- `diarization.json`;
- `chunks.json`.

Frames are **streamed** at 25 fps, the rate LatentSync runs at. The video is never loaded whole. Only boxes, landmarks and small face crops are kept.

1. **Shots:** PySceneDetect `ContentDetector`, run on downscaled frames on the CPU. It's already in the venv. Every later step works within one shot.
2. **Faces:** SCRFD (`det_10g` from InsightFace `buffalo_l`) on every frame, with a detection size of 640, running on the GPU through onnxruntime. This is the same detector LatentSync uses, so a face we keep will also be found by LatentSync.
3. **Tracks:** detections in neighbouring frames are linked when their boxes overlap enough (IoU ≥ 0.5). Gaps of up to 10 frames are bridged by interpolation (Light-ASD's demo value). Tracks shorter than 0.5 s are dropped.
4. **Face identity:** an ArcFace embedding (`w600k_r50`, also in `buffalo_l`) is taken every 1 s along each track. Tracks are clustered into **identities**, so the same person across different shots counts as one face.
5. **Speaking score (Light-ASD):** each track's face is cropped to 112×112 grayscale and paired with the original vocals. Light-ASD gives a speaking score for every frame.
6. **Matching to diarization:**
   - For every diarization turn, inside every shot, take the visible track with the **highest mean score** over that turn. It is that speaker's face if the score is above the threshold.
   - Count votes over the whole video. Each diarized speaker is matched to the identity it wins most often.
   - Where Light-ASD is unsure (the face is turned away or looking down, as in the lecture), the identity mapping decides instead. If that speaker's face is on screen, it gets synced.
   - **Not synced:**
     - **still images:** a track whose face patch barely changes from frame to frame (mean change < 1.0 of 255), e.g. the photo on a title card;
     - a speaker whose identity is never on screen (voice-over);
     - turns where the matched face isn't visible;
     - faces under 40 px tall at native size. These are too small to look good, so they pass through unchanged.

**Output:** `lipsync/plan.json`, with:
- the shots;
- the tracks, as per-frame boxes;
- the speaker-to-identity mapping;
- the **speaking ranges** (next section).

A debug video can also be written, `lipsync/debug.mp4`, with boxes and scores drawn over the frames, to check the result by eye.

### Speaking ranges

These are the parts that actually get synced. There is one list per speaker, each range also tied to a track:

1. **Time while speaking:** the union of two things:
   - the speaker's original segments `[start, end]`;
   - where their dubbed audio actually plays: unit start to unit start + clip length, including overruns past the 1.65× cap.
2. **Clean-up:** pad each range by 0.2 s, merge ranges less than 1 s apart, and drop ranges shorter than 0.5 s.
3. **Fit to the face:** cut each range to where the matched track is visible. Ranges are split at shot cuts and where the track is lost.
4. **Chunking:** split anything longer than **30 s** (`CHUNK_MAX`) into pieces. This is the main RAM control.

### Per-speaker dub audio

Each speaking range is synced to **only that speaker's dubbed voice**. Since 2026-10-22 every fitting unit belongs to a single speaker, because `merged` and `banded` no longer chain across a speaker change. So a speaker's track is just their units, `dub/<id>.wav`, placed at the units' start times. These per-speaker tracks are built at 16 kHz, from the unit files plus `chunks.json`. No change to the dub step is needed.

---

## 2. Lip-sync worker

For each speaking range, in order:

1. **Head crop:** one **fixed square box** for the whole range. A moving box would make the pasted-back result shake.
   - The box is the union of the track's face boxes over the range, enlarged 2.2× around their centre. It is moved to stay inside the frame.
   - The crop is scaled so the face is about 220 px tall. In practice that's a 512 px crop for small faces, never upscaled more than 4×, and a downscale for large faces.
   - It's written as a 25 fps H.264 file (CRF 18). LatentSync then skips its own fps conversion.
2. **Audio:** that speaker's dub track, cut to the range.
3. **LatentSync:** 10 steps, guidance 1.5, DeepCache on, TF32, fp16, seed 1247.
4. **Output:** `lipsync/clips/<range id>.mp4`, the synced crop, plus a record in `lipsync/clips.json` (range, box, scale, timings, a SyncNet score if one was run).

### Making LatentSync safe to run

All of this is done in a **wrapper**, in the style of `test/ls_bench.py`. The LatentSync repo itself stays unmodified.
- **Load the model once** and reuse it for every range. Loading costs 20–45 s, so this matters.
- **Never hit "Face not detected":** the pre-pass only sends frames where SCRFD found the face. If LatentSync's own detector still misses a frame, the wrapper catches it, logs it, and passes that range through unchanged. The job doesn't fail.
- **Smaller model load:** currently the fp32 UNet is built on the CPU, and the 5 GB checkpoint is loaded next to it. That's about 10 GB at once, and the main reason r1 peaked at 11 GB.
  - The wrapper builds the UNet on the GPU, casts it to fp16, and loads the checkpoint with `torch.load(..., mmap=True)`.
  - RAM then only holds the checkpoint file temporarily, as reclaimable page cache rather than a full in-memory copy.
  - VRAM briefly peaks at about 5 GB while the model is built.

---

## 3. Composite

- **Paste-back:** each synced crop is scaled back to its box and overlaid at the range's start time with ffmpeg. This is the `compose.sh` approach.
  - The crop's edges are feathered by 16 px, and only on sides that aren't the frame's edge.
  - Synced ranges **fade in and out over 4 frames**, so the mouth doesn't visibly jump where syncing starts and stops.
- **Frame rate:** the crops are 25 fps and the source keeps its own rate, which is 30 fps for the test videos. ffmpeg repeats crop frames as needed.
- **Output:** a single encode of the full video. Video is H.264 at CRF 18. Audio is `dubbed_audio.wav` as track 1 and the original audio as track 2, as `dubbed.mp4` already has.
  - The output is `lipsynced.mp4`. `dubbed.mp4` is kept.

---

## Resource limits

Measured in r1 (50 s of 640×640 crop, no limits): **11.0 GB RAM peak, 5.7 GB VRAM peak**. The machine has 62 GB of RAM, shared with other users, and 2 × 16 GB GPUs.

| Limit | How | Value |
|---|---|---|
| **RAM, hard cap** | The worker runs as `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 …`. User-level systemd is running here, with the memory controller enabled. If the cap is hit, the system kills the worker only, and the run shows an error | 12 GB |
| **RAM, by design** | 30 s chunks; frames streamed in the pre-pass; the UNet loaded straight to the GPU | expected **4–5 GB peak**, whatever the length |
| **VRAM, torch** | `torch.cuda.set_per_process_memory_fraction(0.6)` | at most about 9.8 GB |
| **VRAM, onnxruntime** | `gpu_mem_limit` = 2 GB and `arena_extend_strategy = kSameAsRequested`. Currently it's unlimited | at most 2 GB |
| **GPU choice** | only a free GPU: the first with no compute processes on it and at least 8 GB free. Refuse to start otherwise | 1 GPU |
| **Concurrency** | one lip-sync job at a time across the app. Others wait in a queue | 1 |
| **Disk** | crops and clips go under `storage/<run>/lipsync/`. About 20–30 MB per minute of synced face. Deleted with the run | — |

`ulimit -v` won't be used. CUDA reserves huge amounts of virtual address space, so it would kill the job straight away.

### Expected RAM and VRAM per stage (estimates, to be measured)

| Stage | RAM | VRAM |
|---|---|---|
| Pre-pass (streamed frames, SCRFD, ArcFace, Light-ASD) | 1–2 GB | 2–3 GB |
| LatentSync, model loaded | about 2 GB | about 4 GB |
| LatentSync, one 30 s chunk of 512 px crop | + about 2 GB (frames, face crops, restored frames) | about 6 GB |
| Composite (ffmpeg) | under 1 GB | — |

## Time (1 GPU, estimates)

| Stage | Cost |
|---|---|
| Pre-pass | about 0.3–0.5× the video's length |
| LatentSync | about **6 s per second of synced face** (r4: 5:02 for 50 s), plus 20–45 s to load the model once |
| Composite | about 0.3× the video's length |

**Example:** the 1:04 GMM lecture with about 45 s of speaking comes to roughly **5–6 minutes** in total. LatentSync is about 90% of that.

---

## App integration

These are the steps after the standalone version is validated.

- **Endpoint:** `POST /v2/runs/{id}/lipsync` for a run at stage `dubbed`.
- **Statuses:** `lipsync_queued` → `lipsync_analysing` → `lipsyncing` (with `done` / `total` ranges) → `lipsynced`, or `error` with `failed_at`.
- **Progress:** the worker writes `lipsync/progress.json`. The app polls it and the worker's exit code. Any output from the worker is untrusted input to the app and only shown in logs.
- **`run.json`:** gets a `lipsync` record with:
  - ranges synced and skipped, with the reasons;
  - the speaker-to-identity mapping;
  - timings per stage;
  - peak RSS and peak VRAM.
- **Re-dubbing** a run deletes `lipsync/` and `lipsynced.mp4`. They no longer match the new audio.
- **Docs:** `pipeline_final.md` gets a lip-sync step.
- **UI:** a separate task.

## Phases

1. **Set up Light-ASD.** You run the commands below. Nothing new should need pip, because torch, `python_speech_features`, `scenedetect` and OpenCV are already in the venv.
   ```
   cd /data1/pratyaymishra_data/latentsync
   git clone https://github.com/Junhua-Liao/Light-ASD
   ```
   I'll check that the pretrained weights come with the repo. If they don't, I'll give you the download command.
2. **Pre-pass,** standalone. Write `plan.json` and `debug.mp4` for:
   - the **GMM lecture** (`0b7f1bc0…`): one speaker, face small and looking down;
   - the **CNBC interview** (`e01686…`): two speakers.

   Check by eye that the right face is picked for each turn.
3. **Lip-sync worker,** standalone, with the memory limits. Compare with r4 on:
   - quality, using the SyncNet score from `eval/eval_sync_conf.py`;
   - time;
   - **peak RSS** (`/usr/bin/time -v`) and **peak VRAM**.
4. **Composite.** Check the seams and the 4-frame fades.
5. **App integration** (endpoint, statuses, `run.json`, docs).

## Open questions

- **Light-ASD on hard faces:** how well it does on small, downward-looking faces like the lecture's. The identity fallback should cover it; phase 2 will show.
- **Speaker-to-face mismatches:** e.g. diarization merging two people into one speaker. Plan: sync only turns where Light-ASD agrees, and log the rest.
- **`torch.compile`:** not tried; it might save 10–25% on the denoising. It can wait until after phase 3.
- **Close-ups:** output enhancement, or LatentSync 1.6 at 512 px, which needs its VRAM checked against 16 GB. Both left for later.

## Phase 2 results (2026-10-22)

| | GMM lecture `0b7f1bc0…` (63.5 s) | CNBC interview `e01686…` (49.4 s) |
|---|---|---|
| Shot cuts | 4, all real: 3.32, 6.24, 9.56, 13.4 s | 5, all real: 4.28, 14.52, 18.8, 37.52, 47.2 s |
| Tracks | 2: the title-card photo (static, excluded) and the lecturer (66 px, found in 100% of frames) | 9, all found in 100% of frames, 93–265 px |
| People / mapping | 1; S1 → the lecturer | 2; S1 → the interviewer, S2 → the guest |
| Turns | 10 of 10 picked by speaking score | 8 of 8 picked by speaking score; the listener scores below 0 in every two-shot |
| Ranges | 13.56–38.4 s and 38.4–63.24 s (split at 30 s) | 6, one per shot, switching at 18.72 / 18.8 s |
| Peak RAM / VRAM | 1.9 GB / 1.3 GB | 1.9 GB / 1.3 GB |
| Time (no debug) | 36 s (0.57×) | 23 s (0.46×) |

Face detection is most of the time (14–20 s). Detecting on every second frame and interpolating would roughly halve it, if needed.

## Phase 3 results (2026-10-22)

[lipsync/worker.py](lipsync/worker.py), run as `lipsync/run.sh worker <run dir>`. SyncNet scoring for tests: [lipsync/syncscore.py](lipsync/syncscore.py) (`run.sh syncscore <run dir>`). 1 GPU, RAM cap 12 GB.

| | GMM lecture | CNBC interview |
|---|---|---|
| Ranges synced | 2 of 2 (49.7 s) | 6 of 6 (49.3 s) |
| Worker wall clock | 295 s (4.6× the video) | 302 s (6.1×) |
| LatentSync per synced second | 5.6 s | 5.8 s (short ranges cost more: 7 s for a 2.2 s range) |
| Peak RAM (anonymous / with mapped files) | 5.4 / 6.2 GB | 3.9 / 6.2 GB |
| Peak VRAM (nvidia-smi / torch) | 7.8 / 5.9 GB | 7.6 / 5.9 GB |

SyncNet confidence per range (synced vs the same crop unsynced with the dub; higher is better):

| Run | Range | Shot | Face | Synced | Unsynced |
|---|---|---|---|---|---|
| GMM | 0, 1 | lecturer, small | 66 px | 6.66, 7.21 | 0.71, 0.69 |
| CNBC | 1, 3, 5 | close-ups | 241–265 px | 7.29, 6.73, 3.27 | 0.91, 0.48, 1.85 |
| CNBC | 4 | wide two-shot, guest | 100 px | 3.77 | 1.06 |
| CNBC | 0, 2 | wide two-shot, interviewer | 95–97 px | **2.32, 1.02** | 2.26, 1.30 |

The benchmark's single-GPU run r4 scored 6.66 on the same lecture. The two interviewer ranges in the wide shot show no improvement. Scoring costs about 45 s per run for both clips of every range (about 0.9× the video), peak RAM 3.2 GB.

### Keep-or-drop check (built 2026-10-22)

The worker scores every synced clip with SyncNet, and the same crop unsynced with the same audio. A range is kept only if it scores **≥ 3.0** (`KEEP_MIN`) and **≥ 1.5 more** than unsynced (`KEEP_GAIN`). Otherwise it's `rejected` and stays as in the original. SyncNet's minimum face track is lowered to 25 frames (1 s); a clip it can't score is rejected.

CNBC result: kept 1, 3, 4 (38.6 s); rejected 0 and 2 (the interviewer in the wide shot: 2.31 vs 2.26, 0.93 vs 1.30) and 5 (the guest's 2.2 s close-up: 3.24 vs 1.85, a lead of 1.39). The check took 44.9 s (0.91× the video), and the worker 346 s wall clock (7.0×). Peak VRAM rose to 9.6 GB (nvidia-smi) during scoring, close to the 9.8 GB torch cap. The worker now frees LatentSync's cached GPU memory before scoring.
