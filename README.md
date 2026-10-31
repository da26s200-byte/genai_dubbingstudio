# Dubbing Studio

A web app that dubs a video into another Indian language (or English). You give it a video and it separates speech
from background sound, works out who speaks when, transcribes and translates each segment, speaks the translation
in a voice that matches each speaker, fits the new speech to the original timing, and can lip-sync the faces to
the new audio. You can check and change every step in the browser before moving on.

- Backend: FastAPI ([backend/](backend/)), port 8000
- UI: one page, [ui/index.html](ui/index.html), served by the backend at `/`
- Lip-sync and face analysis: GPU subprocesses in a separate venv ([lipsync/](lipsync/))
- Full pipeline reference: [pipeline.md](pipeline.md)

## Features

**Input**
- Upload a video, or paste a YouTube link (up to 720p and 60 minutes; only the part you choose is downloaded).
- Optionally dub only a time range of the video.
- Source languages: the Bodhan ASR set (Hindi, English, Bengali, Tamil, Marathi, and about 20 more Indian
  languages). Target languages: the Bodhan translation set.

**Audio and speakers**
- Speech is separated from the background with Mel-Band RoFormer. Cheering and laughter are separated too and
  kept in the background track, so they are not dubbed.
- Speaker diarization (NVIDIA Nemotron) and gender detection (wav2vec2) for each speaker.
- Face tracking and active-speaker detection (Light-ASD) correct the audio-only diarization by checking whose face
  is visibly speaking. Each speaker gets a face thumbnail in the UI.

**Transcript and translation**
- Speech is cut into pieces at pauses and transcribed piece by piece. Failed pieces are retried once.
- An LLM check (Gemma) decides which cuts to rejoin so that sentences are not translated in fragments.
- An LLM clean-up pass (Gemini Flash-Lite) fixes misheard words, names and punctuation, and removes fillers and
  stutters. It does not rephrase. Edits that change too much are rejected automatically.
- Batched translation, followed by an LLM translation check. The check fixes translations that are too long for
  their time slot, too literal, use the wrong gender, are mistranslated, and so on. You can edit the check's
  prompt for each run, and undo its changes.
- Slow speakers (long pauses mid-sentence, e.g. lectures at a whiteboard) are detected. Their segments get extra
  stopping points so the dub can pause where the speaker pauses.

**Dub**
- Text-to-speech (Bodhan `indic-speak`) with an automatically chosen voice per speaker, picked by gender and how
  much they talk. You can preview and change voices and set a speaking style (news, lecture, audiobook, …).
- Timing fit: each clip is sped up only as much as its slot needs (never slowed down, at most 1.65×). Its pauses
  are matched to the original speaker's pauses. Its loudness is matched to the original speaker.
- Mixed back over the original background. The output MP4 has the dubbed audio as the default track and the
  original audio as a second track.

**Lip-sync (optional)**
- LatentSync 1.5 regenerates the mouth region for each speaking range. A SyncNet score gates each clip: a clip is
  kept only if it is clearly better synced than the original, otherwise the original frames stay.

**Editing**
- Edit any transcript or translation, move a segment to another speaker or a new one, split a segment at the
  playhead, delete a segment (its span falls back to the original audio and video), or set a speaker's gender by
  hand.
- An edit re-runs only the affected segment: ASR → clean-up → translation → check → TTS → fit → remix →
  lip-sync. The rest of the dub stays as it is.

## Setup

### Requirements

- Linux with NVIDIA GPU(s). The backend models need about 6 GB of VRAM. Lip-sync needs a GPU with at least 8 GB
  free and peaks at about 10–11.5 GB.
- `ffmpeg` on the `PATH`.
- `systemd-run --user`, which lip-sync uses to cap its RAM.
- Python 3.10.
- API access: Bodhan (ASR, translation, TTS), OpenRouter and Hugging Face.

### 1. Backend environment

The repo has no `requirements.txt` yet. The backend venv (`venv/`) was built with roughly these packages:

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install fastapi uvicorn python-multipart requests numpy scipy soundfile librosa \
            transformers accelerate pyyaml ml-collections imageio-ffmpeg yt-dlp \
            melband-roformer-infer
```

### 2. Model weights

Put the local checkpoints in `models/`. The folder is gitignored and the backend does not download them:

```
models/
  melband-roformer-kim-vocals/                       # vocal separation
  roformer-model-mel-roformer-crowd-aufr33-viperx/   # crowd / laughter separation
  wav2vec2-age-gender/                               # audeering wav2vec2 age-gender
```

`nvidia/Nemotron-3-Diarization` is fetched from Hugging Face on first use, so it needs `HF_TOKEN`.

### 3. Lip-sync environment (optional)

Face analysis and lip-sync run in a separate venv, because LatentSync, InsightFace and ONNX Runtime need
different versions from the backend. [lipsync/run.sh](lipsync/run.sh) expects:

```
/data1/pratyaymishra_data/latentsync/
  venv/          # LatentSync requirements + insightface, onnxruntime-gpu, scenedetect, DeepCache, python_speech_features
  LatentSync/    # LatentSync 1.5 repo with checkpoints/
  Light-ASD/     # active-speaker detection
```

To put it somewhere else, change `VENV` in `lipsync/run.sh` and the paths in `lipsync/*.py`. Without this
environment, the faces step fails without stopping the run (the audio-only diarization is kept), and lip-sync is
unavailable.

### 4. Keys

Both key files are gitignored. Environment variables take precedence over them.

`bodhan.txt`:
```
asr: <key>
translate: <key>
tts: <key>
openrouter: <key>
```
or set `BODHAN_ASR_KEY`, `BODHAN_TRANSLATE_KEY`, `BODHAN_TTS_KEY`, `OPENROUTER_API_KEY`.

`keys.txt` (read by `run_app.sh`):
```
hf - <hugging face token>
```
or set `HF_TOKEN`.

### 5. Run

```bash
./run_app.sh
```

Then open `http://<host>:8000/`.

- The script puts the backend on the GPU with the most free memory. Set `CUDA_VISIBLE_DEVICES` to choose a GPU
  yourself.
- Press `r` in the terminal to restart the server with fresh code. This interrupts any run in progress.
- Press `Ctrl+C` to stop it.
- `LIPSYNC_MEM_MAX` (default `12G`) caps lip-sync RAM.

## Codebase overview

```
backend/
  main.py        FastAPI app: audio extraction, trimming, source separation, downloads, serves ui/
  studio.py      /v2 router: run state, stage orchestration, edit endpoints (the conductor)
  youtube.py     probe + partial download via yt-dlp
  diarization.py Nemotron diarization, turn clean-up, applying face/ASD fixes
  gender.py      per-speaker gender
  portraits.py   speaker face crops
  cuts.py        pause-based splitting, ASR per piece, LLM cut check, short joins
  asr.py         Bodhan ASR, merging pieces into chunks, slow-speech marking, LLM transcript clean-up
  translate.py   batched Bodhan translation, mapping back onto pieces
  review.py      LLM translation check
  tts.py         voices, voice choice, Bodhan TTS
  samples.py     voice preview clips
  dubbing.py     timing fit (speed + cadence), mix and mux
  openrouter_credits.py  credit balance helper
lipsync/
  run.sh         launcher: free GPU, RAM cap, LatentSync venv
  faces.py       shots, face tracks, people, active-speaker scores (runs during diarization)
  prepass.py     speaking ranges per speaker → plan.json
  worker.py      LatentSync per range, paste-back → lipsynced.mp4
  syncscore.py   SyncNet gate
ui/index.html    the whole Studio UI
storage/<run_id>/  one folder per run (gitignored)
```

### How the pipeline is structured

The pipeline is a series of **stages**, each a background thread started by an endpoint in
[backend/studio.py](backend/studio.py). The UI polls `GET /v2/runs/{id}` and shows the state.

```
POST /v2/runs                 diarize    trim → audio → separate → diarize + gender → faces/ASD → portraits → pause-split
POST /v2/runs/{id}/transcribe transcribe ASR per piece → cut check → short joins → merge → clean-up
                              translate  (chained when a target is given) translate → translation check
POST /v2/runs/{id}/dub        dub        TTS per chunk → fit → mix + mux
POST /v2/runs/{id}/lipsync    lipsync    prepass → LatentSync + SyncNet gate → paste back
```

The design rests on four ideas. They explain most of the code:

1. **The run folder is the source of truth.** Each run is `storage/<run_id>/`. `run.json` holds the run state
   (stage, stale results, voices, timings, stats). `chunks.json` holds the segments, and every stage adds fields
   to it. In-memory records are a cache: they can always be rebuilt from disk with `_load`. Raw model replies are
   kept in `*_raw/` folders for debugging.
2. **Pieces and chunks.** Diarized speech is cut at pauses into **pieces** that are short enough for ASR (≤ 15 s).
   After ASR, pieces are merged into **chunks**, the unit that is translated, spoken and fitted. Each chunk keeps
   its pieces in `sub_chunks`. Their timings drive the cadence fit and slow-speech handling.
3. **Stages move forward; redoing one marks the later ones stale.** `info["stage"]` is the furthest stage reached.
   Redoing an earlier stage lists the later results in `info["stale"]` instead of deleting them.
4. **Edits are local.** Per-chunk flags (`text_edited`, `translation_edited`, `retranslate`, `refresh`,
   `dub_before`, `moved_from`) record what changed. `_refresh_step` redoes only the affected chunks, all the way
   through the remix and the lip-sync update.

### Why the code is split this way

- **One orchestrator, many workers.** [studio.py](backend/studio.py) does no signal processing and no model
  inference. It decides what runs next, owns the run state, and saves it. Every other backend module does one job
  on a list of chunks plus the run folder (`cuts.py` cuts, `translate.py` translates, `dubbing.py` fits and mixes)
  and does not know which stage it is in. The full pipeline and the single-segment refresh can therefore call the
  same functions, usually with an `only=…` argument that limits the work to some chunks.
- **`main.py` owns the heavy media code.** Source separation (the GPU model, which is loaded once and warmed up at
  startup) and the ffmpeg helpers live in `main.py`. `studio.configure(...)` passes them to the orchestrator, so
  `studio.py` never loads a model itself and stays a plain coordinator.
- **Lip-sync and face analysis run in a separate process and venv.** LatentSync, InsightFace and ONNX Runtime need
  library versions that conflict with the backend's. They also use a lot of VRAM and RAM and can crash. Running
  them through [lipsync/run.sh](lipsync/run.sh) as a subprocess has three effects:
  - they get their own GPU and a hard RAM cap;
  - if they are killed, the web server keeps running;
  - the two sides exchange data only through files in the run folder (`faces.json`, `plan.json`, `clips.json`,
    `progress.json`).
- **The UI is a single static page that polls.** Steps run for minutes in background threads. The page asks for
  the run's state about once a second and renders it. Closing the browser loses nothing, because the state is in
  `storage/` and not in the page.

### The logic of each stage

**1. Ingest and diarization: get clean speech and know who is talking.**
- *Separation comes first.* Every later audio step works better on clean speech, and the background track is needed
  at the end for the remix.
  - Mel-Band RoFormer pulls out the vocals. Everything else becomes `bg_noise.wav`.
  - The vocal model also counts cheering and laughter as "vocals". A second model takes those out of the vocals and
    puts them back in the background, so they are kept and not dubbed over.
- *Diarization runs on the vocals.* Its output, `vocals_16k.wav`, is "the original speech" for every later step.
  The audio-only result is then **corrected with video**: when a face clearly speaks during a turn, that turn's
  speaker can be split, merged or relabelled. Two similar voices fool an audio model, but rarely fool
  active-speaker detection. If face analysis fails, the audio-only result is kept.
- *The speech is cut into small pieces at every pause of 0.5 s or more.* Short pieces transcribe more accurately,
  stay under the 15 s ASR limit, and record exactly where the speaker paused. Those pause timings are needed later
  to fit the dub.

**2. Transcription: cut small, then rejoin carefully.**
- Each piece is sent to ASR on its own. The two kinds of failure are handled differently:
  - A broken output (a repetition loop, or text in the wrong script) counts as a failure, and the piece is retried
    once later.
  - A key or credit error stops the run at once, instead of failing every piece. The ASR key is also checked before
    the GPU work starts, so a run does not fail after several minutes of separation.
- *Translating half-clauses separately ruins the grammar.* This matters most from English (subject–verb–object)
  into Hindi and most Indic languages, where the verb comes last and has to move across the cut. Gemma looks at
  each cut between two pieces of the same speaker and decides to keep it or join it. Very short fragments are
  joined to a neighbour, because TTS sounds unnatural on a few words.
- The joined pieces become **chunks**, and the original pieces are kept inside each chunk. The cuts that were kept
  still matter: they tell the fit where the speaker paused.
- *Clean-up happens after the merge.* Fixing punctuation and misheard words needs whole sentences. An LLM tends to
  paraphrase, so `_light_edit` rejects any reply that drops or adds too many words. The original text is kept in
  `text_raw`.
- *Slow speakers are found from their pauses, not their word rate,* because word rate depends on the language.
  Slow chunks get extra commas at their long pauses, so the dub has somewhere to pause too.

**3. Translation: fit the meaning to the time available.**
- Chunks are translated in numbered batches. One request with many lines stays under the gateway's rate limit
  (about 16 requests a minute) and lets the model see the neighbouring lines. If a batch comes back with markers
  missing or duplicated, it is split in half and retried, so one bad line cannot break the lines around it.
- Each chunk's translation is then sliced back onto its pieces, aligned by sentence, so the per-piece views and
  the timing stay in line.
- *Machine translations are often too long for their slot,* which would force an unnatural speed-up later. They can
  also be too literal, or use masculine verb forms for a female speaker. The translation check tells the LLM how
  many characters fit each slot and what each speaker's gender is. Its edits are validated: for example, a "too
  long" fix that comes back longer is rejected. The old text is kept so every edit can be undone.

**4. Dub: make the new speech take the speaker's time and rhythm.**
- One TTS clip is made per chunk. Each speaker is given a voice that matches their gender, and the speakers who
  talk most get the best voices.
- *Each clip is fitted to its own slot, independently of the others.*
  - It is sped up only as much as needed, and never slowed down. Spare time goes into pauses instead.
  - If any chunk in the run needs a big speed-up (more than 1.35×), every chunk is played at least 1.1×, so a fast
    segment next to a normal-speed one does not sound jarring.
  - The clip's pauses are paired with the speaker's pauses by how far through the speech they fall. Each paired
    pause is stretched so the dub starts speaking again when the speaker does on screen.
- *The mix puts the original vocals back into the gaps between segments.* This keeps breaths, laughs and other
  non-speech sounds, and it is also why a deleted segment simply plays the original audio.

**5. Lip-sync: only keep what helps.**
- Only the ranges where someone visibly speaks are regenerated: one speaker, one shot and one tracked face per
  range.
- SyncNet scores every generated clip against the original crop. A clip that is not clearly better is dropped and
  the original frames stay, so a bad generation never makes the video worse.

### Recurring patterns

These patterns appear in several modules. Follow them when you add a step:

- **Windows with context.** The LLM passes send 25–40 items per request, plus a few neighbours on each side that
  the model can read but not edit. This keeps requests small without losing context.
- **Split in half on a bad reply.** A truncated or malformed reply makes the window or batch split in half and
  retry, down to single items. Translation, clean-up and the translation check all do this.
- **Optional steps may fail.** Only missing keys or credits stop a run. Faces/ASD, clean-up and the translation
  check leave the earlier data in place when they fail and record the error in `run.json`.
- **Keep the before-text and respect the user.** Automatic edits keep the old text (`text_raw`,
  `translation_original`). Segments the user edited (`text_edited`, `translation_edited`) are never overwritten.
- **Log raw replies.** Every external call writes its request and reply to a `*_raw/` folder in the run, without
  the API key, so a bad result can be traced back to its source.
- **Change in-memory state only by replacement.** Background threads and HTTP requests read the same run records.
  `_set` swaps in a new record (with a bumped `version`) instead of editing one in place. `_claim` stops two steps
  from running on the same run at once.

