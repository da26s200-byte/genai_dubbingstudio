# Pipeline

Living description of what the pipeline currently does. Update this file whenever the pipeline changes.

> The main UI at `/` now runs the **studio flow** (upload → diarize → transcribe on request, with past runs), documented in [pipeline_final.md](pipeline_final.md). This file describes the full pipeline, whose endpoints are unchanged; its UI is now `ui/legacy.html`, served at `/legacy.html`.

_Last updated: 2026-10-21 (portion selection; steps run in the background with per-segment progress; three user-started steps: transcribe → translate → speech & dub; loadable checkpoints; fitting merges same-speaker chunks less than 1 s apart; ASR chunking v4: global split, runs break at 4 s gaps; diarization drops turns that are silent in the vocals stem; dubbing's final mix and mux moved into `_mix_and_mux`, shared with the studio's speed-up-only dub; tts.synthesize_chunks takes an optional speaking style. 2026-10-22: `Retry-After` honoured up to 300 s; ASR, translation and TTS skip chunks already done and write chunks.json even on a fatal error, so a retry only resends what failed)_

## Overview

A FastAPI backend ([backend/main.py](backend/main.py), [backend/diarization.py](backend/diarization.py)) takes an uploaded video and:

0. optionally cuts out the portion the user picked (everything below then works on that portion only),
1. extracts its audio,
2. separates it with Demucs into **vocals** and **bg_noise** (all non-vocal stems summed),
3. diarizes the vocals with NVIDIA Nemotron-3-Diarization (who speaks when),
4. detects every pause in the vocals and records them, then cuts the turns into **ASR chunks**: single-speaker, at most 20 s each including padding, cut at pauses,
5. transcribes each chunk with the hosted **Bodhan Indic-Transcribe** API, in the language the user picked,
6. translates the transcripts with the hosted **Bodhan translate** API into the target language the user picked, several chunks per request,
7. reads each translated chunk aloud with the hosted **Bodhan TTS** API (`indic-speak`), one voice per speaker, one request per chunk,
8. fits each TTS clip to its chunk's time slot (consecutive chunks of one speaker less than 1 s apart are fitted as one unit). That means compressing pauses, borrowing nearby silence, **one global speed-up**, then quadratic pause stretching for clips that end early. It then mixes the dub with `bg_noise.wav` and writes `dubbed.mp4` with **both the translated (default) and the original audio tracks**. The UI can switch between them, and a **debug panel** re-fits a finished run with other settings, without API calls.

This runs in three steps, each started by the user and run in a **background thread**; the UI polls `GET /status/{job_id}`, which carries per-segment results while a step runs:
- steps 0–5 (`POST /upload`) end at a **checkpoint** (status `transcribed`). The original subtitles fill in segment by segment as ASR returns them;
- step 6 (`POST /translate/{job_id}`) starts when the user presses Translate. Translations fill in as each batch returns. It ends at status `translated`;
- steps 7–8 (`POST /continue/{job_id}`) start when the user presses "Generate speech & dub", with the voices they picked. The UI shows TTS progress per segment.

Any saved job can be loaded again from its checkpoint (`GET /checkpoints`, `GET /checkpoint/{job_id}`) and continued from where it stopped.

The same server also hosts the test UI from `ui/` at `/`.

```
upload ─► (ffmpeg trim to [start, end], re-encoded) ─► input.mp4
video ─► ffmpeg ─► audio.wav ─► Demucs htdemucs ─┬─► vocals.wav ─► ffmpeg 16k mono ─► vocals_16k.wav
 (input.*)       44.1k stereo    (4 stems)       │                                        │
                                                 └─► bg_noise.wav (drums+bass+other)      ▼
                                                                              Nemotron-3-Diarization
                                                                                          │
                                                       flatten ─► clean ─► relabel ─► diarization.json
                                                                                          │
                                          energy envelope ─► pause detection ─► pauses.json
                                                                                          │
                                                  chunking (runs, greedy cut at last ≥1s pause, 20s cap incl. padding)
                                                                                          ▼
                                                        chunks/<id>.wav ─► Bodhan API (one at a time)
                                                                                          ▼
                                                                              chunks.json (with text)
                                                                                          │
                                       batches of ≤30 chunks / ≤700 chars ─► Bodhan /translate (one at a time)
                                                                                          ▼
                                                                     chunks.json (with text + translation)
                                                                                          │
                                         one request per chunk ─► Bodhan /v1/audio/speech (one at a time)
                                                                                          ▼
                                                                    tts/<id>.wav (24 kHz mono) + chunks.json
                                                                                          │
   per chunk: RMS pauses (incl. word gaps) + gain to match the original ─► merge same-speaker chunks < 1 s apart into units
   per unit: compress pauses ─► borrow ≤1s silence ─► needed speed
   global speed S = p95(needed) ─► every unit: atempo S; early units: stretch pauses k·p² ─► pad/trim
                                                                                          ▼
                                     dub track (24 kHz) ─► 44.1 kHz stereo ─► + bg_noise.wav ─► dubbed_audio.wav
                                                                                          ▼
                                                     input video + original audio + dubbed audio ─► dubbed.mp4
```

## Setup at startup

| Item | Value |
|---|---|
| Storage root | `storage/` at the project root, created if it doesn't exist |
| ffmpeg | Binary that ships with `imageio_ffmpeg` (`get_ffmpeg_exe()`), so no system ffmpeg is needed |
| Device | `cuda` if available, otherwise `cpu` (Demucs and the diarizer both use it) |
| CORS | Fully open (`*` for origins, methods and headers) |
| Job registry | In-memory dict `jobs: {job_id: {...}}`, lost on restart. Records are replaced, never changed in place (`_update`), so `/status` can serialise one while a step's thread moves on. A job saved to disk is put back in memory when it's loaded or continued (`_load_job`) |
| Background steps | Each step runs in a daemon thread (`_start`). A job whose status is a running one (`RUNNING`) can't start another step: 409. An exception sets status `error` with `error`, and the record keeps everything else, including `stage` |
| Separator | `demucs.api.Separator(model="htdemucs")`, loaded **at server start** in a background thread and reused. The thread also runs it once on 8 s of noise (one full window), so model load and first-use GPU setup are done before the first video. A request that arrives during the warm-up waits for it (`_separator_lock`). If the warm-up fails, it's logged and the first request loads the model as before |
| Matmul precision | `torch.set_float32_matmul_precision("high")` is set at import: float32 matrix multiplies use TF32 on GPUs that support it (Demucs' transformer). Convolutions already did |
| Diarizer | `nvidia/Nemotron-3-Diarization` (100M parameters, up to 8 speakers), loaded lazily on first use and reused, bf16 on GPU and float32 on CPU. Needs a `transformers` release with the model and the weights from Hugging Face (`HF_TOKEN` is read from the environment if the repo asks for it). Imported lazily, so the server starts without it |
| Gender model | `audeering/wav2vec2-large-robust-24-ft-age-gender` ([backend/gender.py](backend/gender.py)), loaded lazily on first use from `models/wav2vec2-age-gender/` and reused (GPU if available). Needs `transformers` and the downloaded weights; if either is missing, diarization still finishes and every speaker's gender is "unknown" (`gender_error` in `diarization.json`) |
| ASR | Hosted Bodhan API ([backend/asr.py](backend/asr.py)), model `indic-transcribe` |
| Translation | Hosted Bodhan API ([backend/translate.py](backend/translate.py)), `POST https://api.bodhan.ai/v1/chat/completions` with `model=indic-translate`. Uses the same retry settings as ASR |
| TTS | Hosted Bodhan API ([backend/tts.py](backend/tts.py)), `POST https://api.bodhan.ai/v1/audio/speech` with `model=indic-speak`. Uses the same retry settings as ASR |
| Bodhan keys | ASR, translation and TTS use **separate keys**. `asr.api_key(service)` reads the env var `BODHAN_ASR_KEY` / `BODHAN_TRANSLATE_KEY` / `BODHAN_TTS_KEY` if set, otherwise the `asr:<key>` / `translate:<key>` / `tts:<key>` line in `bodhan.txt` in the project root. All three are checked at the start of each upload |

## Stages

The job runs in **three user-started steps**. Each one runs in a background thread and returns at once; `GET /status/{job_id}` shows its progress:

| Step | Endpoint | Stages | Status while running | Ends with status |
|---|---|---|---|---|
| 1. Transcribe | `POST /upload` | 1b–6: trim, audio extraction, separation, diarization, chunking, ASR (`process_source`) | `uploaded`, `trimming`, `extracting_audio`, `separating`, `diarizing`, `chunking`, `transcribing` | `transcribed` (checkpoint saved) |
| 2. Translate | `POST /translate/{job_id}` | 7: translation (`process_translate`) | `translating` | `translated` |
| 3. Speech & dub | `POST /continue/{job_id}` | 8–9: TTS, dubbing (`process_dub`) | `synthesizing`, `dubbing` | `done` |

The record's `stage` is the last finished step (`transcribed`, `translated` or `done`). It decides which buttons the UI enables, and it survives an `error`. Step 3 can be called again with other voices: only TTS and dubbing re-run.

**Progress while a step runs.** Each stage calls a `progress()` callback (`_progress`). It publishes a deep copy of the chunks (`chunks`) and a count of finished ones:

| Status | Done / total fields | A chunk counts as done when |
|---|---|---|
| `transcribing` | `asr_done` / `asr_total` | it has `text` or an `error`. Reported after every chunk |
| `translating` | `translate_done` / `translate_total` (chunks with text) | it has a `translation` or a `translation_error`. Reported after every **batch** (up to 30 chunks, ≤700 chars), so translations arrive in groups |
| `synthesizing` | `tts_done` / `tts_total` (chunks with a translation) | it has a `tts_file` or a `tts_error`. Reported once after the previous run's TTS fields are cleared, then after every chunk |

### 1. Upload (`POST /upload`)
- Takes a multipart file field named `file` and two **required** form fields: `language`, the spoken language (a code from `asr.LANGUAGES`), and `target_language`, the language to translate into (a code from `translate.LANGUAGES`). Voices are chosen later, in step 3.
- **Optional portion:** `range_start` and `range_end`, in seconds of the uploaded video. If either is given, only `[range_start, range_end]` is processed (a missing end means to the end of the video). 400 if the end isn't after the start.
- Before saving anything, it returns 400 if either language isn't supported, and 500 if any Bodhan key (ASR, translate or TTS) can't be found.
- Creates a job ID with `uuid4().hex` and the folder `storage/<job_id>/`.
- Saves the upload as `input<ext>`, keeping the original extension (`.mp4` if there is none). **With a portion,** it's saved as `original<ext>` instead, and stage 1b writes `input.mp4`.
- Sets the status to `uploaded`, starts `process_source()` in the background and **returns at once**: `{"status": "uploaded", "job_id": "...", "language": "en", "target_language": "hi", "range": [12.0, 95.5]}` (`range` is null for the whole video).

### 1b. Trim (status `trimming`, `_trim`, only with a portion)
- `ffmpeg -ss <start> -i original.* -t <end − start>`, keeping the first video and audio stream. It's **re-encoded** (libx264 `veryfast`, CRF 18, yuv420p; AAC 192k; `+faststart`), so the cut is exact rather than snapped to a keyframe.
- Output: `input.mp4`. Every later stage, every timestamp in the job's JSON, and `dubbed.mp4` refer to this cut, starting at 0.
- `input_url` (`/download/<job>/input`) is added to the record once this is done (or right away without a portion). The UI switches to it so the subtitles line up.

### 1c. Checkpoint (end of step 1, status `transcribed`)
- **Saved:** `meta.json` (the languages, `video` = the input file name, `range`, `translated: false`, and step 1's timings and counts) next to `chunks.json`, which holds the transcripts. These two files are the checkpoint. Steps 2 and 3 start from them, so they work after a server restart.
- **Record** (also what `GET /checkpoint/{job_id}` returns for a transcribed job):
  ```json
  {"status": "transcribed", "stage": "transcribed", "job_id": "...", "language": "en", "target_language": "hi", "range": null,
   "elapsed_seconds": 12.3, "diarization_seconds": 20.1, "asr_seconds": 25.3, "asr_failed": 0, "num_speakers": 2,
   "speakers": [{"speaker": 1, "chunks": 9, "seconds": 84.2, "sample_start": 41.2, "sample_end": 58.9, "sample_text": "...", "gender": "female", "gender_confidence": 0.93}, ...],
   "suggested_voices": {"1": "Kavya", "2": null},
   "input_url": "...", "vocals_url": "...", "bg_noise_url": "...", "diarization_url": "...", "chunks_url": "...", "pauses_url": "...",
   "chunks": [ ... ]}
  ```
  - **`speakers`:** each speaker's chunk count and seconds of speech, plus their **longest chunk** as a sample to listen to, and the detected `gender` (`female` / `male` / `unknown`; null for jobs from before gender detection) with its `gender_confidence`.
  - **`suggested_voices`:** the automatic assignment (see stage 8), used to pre-fill the dropdowns. `null` for a speaker of unknown gender: the user picks.
- **Loading** (`GET /checkpoint/{job_id}`): rebuilt from `meta.json` and `chunks.json` (`_record`). The status is the stage, `transcribed`, `translated` or `done`; it's `done` when `meta.json` says translated and `dubbed_audio.wav` exists. A translated record adds `translation_seconds`, `translation_failed`, `translation_requests` and `translation_rate_limits`. A done record adds the `dubbed_*_url`s. While a step is running, the in-memory record is returned instead.

### 1d. Translate (`POST /translate/{job_id}`)
- **Errors:** 404 if the job has no `meta.json`/`chunks.json`, and 409 if a step is running.
- A job that's already translated is returned as it is, with no requests.
- Otherwise it starts `process_translate()` (stage 7) in the background. When that's done, `meta.json` gets `translated: true` and `translation` (`failed`, `requests`, `rate_limits`, `seconds`), and the status becomes `translated`.

### 1e. Speech & dub (`POST /continue/{job_id}`)
- **Body:** `{"voices": {"<speaker>": "<voice>", ...}}`. Speakers left out get a voice automatically.
- **Errors:** 404 if the job has no `meta.json`/`chunks.json`, 400 for an unknown voice, and 409 if a step is running.
- **Runs `process_dub()` in the background:**
  - **Translation** (stage 7) runs first only if the job isn't translated yet. The UI always runs step 2 first.
  - **Then** TTS (stage 8) with the chosen voices and dubbing (stage 9).
- Ends with the full `done` record (stage 10).

### 2. Audio extraction (status `extracting_audio`)
- Runs `ffmpeg -y -i input.* -ac 2 -ar 44100 audio.wav` (`extract_audio`, shared with the studio flow).
- Output: `audio.wav`, stereo, 44.1 kHz. A failing ffmpeg run raises an error.

### 3. Source separation (status `separating`)
- `separate()` (shared with the studio flow): `separator.separate_audio_file(audio.wav)` returns the stems `drums`, `bass`, `other`, `vocals`.
- `vocals.wav` is the `vocals` stem. `bg_noise.wav` is the sum of the other three. Both are 44.1 kHz.
- `elapsed_seconds` times the separation step only (it includes the model load on the first request).

### 4. Diarization (status `diarizing`, `diarize_vocals`)
1. **Downsample:** `vocals.wav` → `vocals_16k.wav` (mono, 16 kHz, pcm_s16le). This file is reused later for ASR and for the energy-based cut fallback.
2. **Run Nemotron-3-Diarization** (`nvidia/Nemotron-3-Diarization`, Hugging Face `transformers`, offline mode: the model cuts the file into its own streaming chunks) on `vocals_16k.wav`, with no speaker count given. A frame counts as a speaker's when its probability is above `THRESHOLD` (0.5); speaker channels (up to 8, ordered by first arrival) become `(speaker, start, end)` segments, which overlap where people talk over each other.
3. **Flatten** to one label per moment. Sorted by start, a partial overlap is cut at the midpoint of the overlap. A segment fully inside the previous one is dropped.
4. **Drop silent turns (`_drop_silent`).** A segment is dropped when fewer than **20 %** (`MIN_VOICED`) of its 20 ms frames are above the silence threshold. The threshold is the same one pause detection uses (stage 5: `SILENCE_DB` below the whole file's 95th-percentile envelope). This is kept because the model works on level-normalised features, so quiet bleed can look like speech. In a stretch with no real speech, Demucs' faint music bleed in the vocals stem (around −73 dBFS, against −20 dBFS for speech) gets boosted and can be marked as a speaker turn.
5. **Clean:**
   - drop segments shorter than **0.3 s**;
   - drop a segment shorter than **0.5 s** when the segments on both sides belong to the same other speaker. It is treated as a pause in that speaker's turn, and the surrounding speaker keeps the label.
6. **Relabel** speakers as `1..n` in order of first appearance.
7. **Gender per speaker (`gender.classify_speakers`)**, inside the same status. From `vocals_16k.wav` and the cleaned turns:
   - Per speaker, take their **longest turns first** (turns under 1 s skipped), at most **30 s** (`MAX_SECONDS`) in all, cut into windows of at most **10 s**.
   - Each window goes through the wav2vec2 age/gender model, which outputs probabilities for female, male and child. The child class is ignored: female vs male is renormalised, then averaged over the windows weighted by length.
   - The result is `female` / `male` when the winning side reaches **0.65** (`MIN_CONF`) and the speaker has at least **3 s** of usable speech (`MIN_SPEECH`); otherwise `unknown`. Then the user picks the voice.
   - If the model can't load or run, `genders` is `{}` and `gender_error` holds the message; the run carries on.
8. Write `diarization.json` (`dropped_silent` counts the segments removed in step 4; `seconds` is the speech the classifier heard):
   ```json
   {"num_speakers": 2, "dropped_silent": 1, "turns": [{"speaker": 1, "start": 0.52, "end": 7.9}, ...],
    "genders": {"1": {"gender": "female", "confidence": 0.93, "seconds": 30.0}, "2": {"gender": "unknown", "confidence": 0.58, "seconds": 12.4}}}
   ```

### 5. Pauses and ASR chunking (status `chunking`, `make_chunks`)
Turns the cleaned turns into chunks of at most 20 s of audio, padding included. Chunks are kept as long as possible, because the ASR API is rate-limited and every chunk is one request. Thresholds are constants at the top of [backend/diarization.py](backend/diarization.py).

| Constant | Value | Meaning |
|---|---|---|
| `LONG_PAUSE` | 4.0 s | A same-speaker gap (between diarization turns) at least this long ends a run. Shorter gaps stay inside the run, so they can be merged into a chunk (the silence is then sent, and billed, as audio) |
| `MAX_AUDIO` | 20 s | Longest audio sent in one ASR request, padding included. The API docs say 30 s per request, but that isn't reliable; 20 s is the working limit |
| `MAX_CHUNK` | 19.7 s | `MAX_AUDIO − 2 × PAD`. Runs longer than this are split, and no chunk's speech span exceeds it, so a chunk with its padding is at most 20 s |
| `MIN_PAUSE` | 0.5 s | Silent stretches at least this long are recorded as pauses |
| `SILENCE_DB` | -30 dB | Frames this far below the **whole file's** 95th-percentile level count as silence |
| `PAD` | 0.15 s | Padding added each side for the ASR cut |
| `SUSTAIN` | 0.2 s | Averaging window for the no-pause fallback |
| `FALLBACK_WINDOW` | 6 s | Where speech goes on for more than `MAX_CHUNK` without a pause, the fallback cut is searched in the last this-many seconds before the limit |

The energy envelope is the 20 ms-frame RMS of `vocals_16k.wav`, smoothed over 100 ms.

Steps, in order:
1. **Pause detection (`find_pauses`)** over the **whole file**:
   - Every frame below `p95(whole envelope) × 10^(SILENCE_DB/20)` is silent.
   - Each stretch of silent frames lasting at least `MIN_PAUSE` is a pause.
   - Written to `pauses.json`:
     ```json
     {"silence_db": -30.0, "min_pause": 0.5, "count": 112, "total_seconds": 141.6,
      "pauses": [{"start": 3.42, "end": 4.6, "duration": 1.18}, ...]}
     ```
   - This includes gaps between speakers and leading/trailing silence, not only pauses inside a turn.
2. **Runs.** Consecutive same-speaker turns are joined into one span (first start to last end, internal gaps included). A speaker change or a gap of at least `LONG_PAUSE` between diarization turns starts a new run.
3. **Short runs pass straight through.** A run whose span is at most `MAX_CHUNK` becomes a single chunk.
4. **Global split (`_split` / `_cut_options`)** for longer runs:
   - **Cut options:** every pause that lies inside the run, weighted by its length. The chunk ends where the pause starts and the next chunk starts where it ends, so the pause belongs to neither chunk.
   - **Fallback cuts:** wherever speech goes on for more than `MAX_CHUNK` without a pause, a cut at the lowest `SUSTAIN`-averaged energy in the last `FALLBACK_WINDOW` before the limit is added (weight 0; the two chunks touch). This guarantees a split exists.
   - **Choice:** a shortest path over the cut options picks the split with the **fewest chunks** of at most `MAX_CHUNK`, and among those, the one with the **most pause time** at its cuts. So a cut is never taken early just because a pause is there, when that would cost an extra chunk later.
5. **Padding.** Each chunk gets `cut_start` / `cut_end` = `start - PAD` / `end + PAD`. The padding is limited to the midpoint of the gap to the neighbouring chunk (any speaker) and clamped to `[0, audio duration]`.

Chunk lengths: at most 19.7 s of speech span, 20 s with padding. A long run is split into as few chunks as fit, so an early pause no longer leaves a short chunk behind (e.g. a 47 s run gives three chunks of 13–16 s rather than 5 + 5 + 15 + 12 s). Short runs, such as a 0.6 s turn by another speaker, or speech isolated by 4 s or more of silence, still become their own chunk.

The history and reasoning behind the chunking rules are in [chunking_strategy.md](chunking_strategy.md).

`chunks.json` (also returned inline in the job record):
```json
[{"id": 3, "speaker": 2, "start": 41.2, "end": 58.9, "cut_start": 41.05, "cut_end": 59.05, "text": null}]
```
`start` / `end` are the speech span (used for display and timing). `cut_start` / `cut_end` are what to cut from `vocals_16k.wav` for ASR. `text` is filled in by stage 6.

### 6. ASR (status `transcribing`, `asr.transcribe_chunks`)
0. **Only chunks still to do:** chunks whose `text` is `null` or that have an `error`. Chunks already transcribed are kept, so a retry only sends the rest.
1. **Cut audio:** each such chunk's `[cut_start, cut_end]` of `vocals_16k.wav` is written to `chunks/<id>.wav` (16 kHz mono PCM16, zero-padded id, e.g. `0007.wav`). The files are kept for debugging.
2. **Transcribe:** each file is sent to `POST https://api.bodhan.ai/v1/audio/transcriptions` with `model=indic-transcribe`, `language=<user's choice>` and a bearer-token key. Requests are sent **one at a time** (`WORKERS = 1`), with a 60 s timeout each. 4 in parallel hit the API's rate limit: 21 of 37 chunks failed with 429. The API docs say up to 30 s of audio per request, but that isn't reliable; chunks are at most 20 s including padding (`MAX_AUDIO`).
3. **Errors:**
   - 429, 5xx and network errors are retried up to 5 times, waiting 5, 10, 20, 40 and 60 s (capped at `MAX_WAIT`). If the server sends a `Retry-After` header (in seconds) asking for longer, that is waited instead, up to 300 s (`RETRY_AFTER_MAX`).
   - The Bodhan dashboard logs successful requests as `openai/indic-transcribe` and requests throttled at the gateway as `indic-transcribe`. It's the same model.
   - 401, 402 or 403 (key or credit problem) fails the **whole job**.
   - Any other failure only fails that chunk: `text` becomes `null` and an `error` field holds the message.
4. **Progress:** after every chunk, its `text` (or `error`) is set and `progress()` is called, under a lock so several workers wouldn't interleave. The UI shows each transcript as it arrives.
5. `chunks.json` is rewritten with the text (UTF-8, native script), even when a fatal error stops the step, so a retry keeps the transcripts that arrived. A chunk that succeeds on a retry loses its old `error`.

Supported languages (25, as listed by the API): as, bn, bhb, bho, brx, doi, en, gu, hi, kn, ks, kok, mai, ml, mni, mr, ne, or, pa, sa, sat, sd, ta, te, ur.

Billing is per second of audio sent, so each run costs roughly the total speech time of the video.

### 7. Translation (status `translating`, `translate.translate_chunks`)
Uses the chat-completions transport, `POST https://api.bodhan.ai/v1/chat/completions`, with:
```json
{"model": "indic-translate", "messages": [{"role": "user", "content": "<text>"}],
 "target_language_code": "hi", "target_script": "codemix", "source_language_code": "en"}
```
- **Script:** `target_script` is `codemix` (`TARGET_SCRIPT`). The output stays in the target's native script, but common English words (technical terms, for example) stay in English. It's left out when the target is English (`en`), because the API rejects codemix there and English output is plain English anyway.
- **Response:** the translation is read from `choices[0].message.content`. It counts as truncated if the body has `truncated: true` or `finish_reason` is `length`.
- **Why not `/translate`:** the API docs recommend `POST /translate`, but the live gateway returned **404** for it on every request (2026-10-20). The console quickstart uses this chat route.
- **`source_language_code`:** sent whenever the spoken language is a translation code, so it's left out for Bhili (`bhb`) and Bhojpuri (`bho`). Older docs list it as required on this route, and newer docs say the source is inferred, so it's harmless either way.
- **Rejected fields:** the API rejects generation settings such as `temperature` or `max_tokens`, so none are sent.

1. **Skip cases:**
   - Chunks without text (ASR failed) aren't translated. Their `translation` stays `null`.
   - Chunks that already have a `translation` are kept, so a retry only sends the chunks that are missing or failed (their `translation_error` is cleared first). Clearing translations made for another target is the caller's job.
   - If `target_language` equals `language`, the text is copied and no requests are made.
2. **Batching (rate limits and context).** Consecutive chunks are packed into batches of at most `MAX_BATCH_CHUNKS` = 30 chunks and `MAX_BATCH_CHARS` = 700 characters of source text (lowered from 4000: batches of ~2,500 chars made the model leave a third of the output in English; single chunks translated fully, small batches are untested). A chunk longer than 700 chars goes in a batch of its own.
   - **Context:** the model's context window is 32K tokens for input plus output. 700 characters stays far below that even for Indic scripts.
   - **Rate limits:** a 10-minute video is usually 2–5 requests instead of one per chunk. The model also sees neighbouring sentences, so the translation has context.
3. **Markers.** Each chunk in a batch is sent as one line `[i] <text>`, with lines separated by blank lines. A single-chunk batch is sent without a marker.
4. **Mapping back (`_parse`):** the output is split on the `[i]` markers. Every marker `1..n` must appear exactly once, and there can be no text before the first marker. Lines without a marker are joined onto the previous chunk.
5. **Bisecting.** The batch is split in half and each half retried (recursively, down to single chunks) when any of these happen:
   - the markers don't map back cleanly;
   - the response has `truncated: true`;
   - the API returns 413 (payload too large).

   If a single chunk still fails, it gets a `translation_error`.
6. **Errors and retries:**
   - **Throttle:** the `indic-translate` model allows about 16 requests per 60 s (measured: the 17th request in a burst got a 429 with `Retry-After: 56`; the per-key header limit of 120 isn't the one that binds). `_throttle()` sends at most `RATE_LIMIT` = 15 requests per `RATE_WINDOW` = 61 s, shared by all jobs, and sleeps when the window is full. Retries count too.
   - **Retries:** 429, 5xx and network errors are retried exactly like ASR (5 retries, waits of 5–60 s, `Retry-After` honoured up to 300 s). With the throttle a 429 should be rare; the server's `Retry-After` (about 56 s) overrides the shorter backoff.
   - **Fails the whole job:** 401 (bad key) or `unsupported_language`.
   - **Fails only the batch's chunks:** any other 4xx, or retries running out. Those chunks get a `translation_error`, and the batch isn't bisected, because that would only add more requests.
7. **Rate-limit headers:** the API publishes its limits in `X-Ratelimit-Api_key-Limit-Requests` and `X-Ratelimit-Api_key-Limit-Max_parallel_requests` (the limits seen so far are 120 requests and 10 parallel per key). Their latest values are returned as `translation_rate_limits`.
8. **Progress:** `progress()` is called after every top-level batch (including its bisected halves), so the UI fills in translations batch by batch.
9. `chunks.json` is rewritten with `translation` (and `translation_error` where one occurred) on every chunk, even when a fatal error stops the step, so a retry keeps the batches that arrived.
10. **Raw responses** are stored for every attempt, including retries, failed requests and split batches, in `translation_raw/<attempt>.json`, numbered from `0001` in the order sent. Each file holds:
   - `attempt` and `time` (UTC);
   - `url`;
   - `request`, the exact JSON body sent, including the `[i]`-marked text (the API key is in a header and isn't stored);
   - `status`, the response `headers` (including `x-request-id` and the rate-limit headers) and `body` exactly as returned, which includes `usage` (token counts). The body is stored as text if it isn't JSON;
   - `error` instead of a response, for network failures.

   Nothing is written when `target_language` equals `language`, because no requests are made.

Target languages (23): as, bn, brx, doi, en, gu, hi, kn, ks, kok, mai, ml, mni, mr, ne, or, pa, sa, sat, sd, ta, te, ur. Bhili (`bhb`) and Bhojpuri (`bho`) can be transcribed but not used as a translation target. Only output tokens are billed.

### 8. Text to speech (status `synthesizing`, `tts.synthesize_chunks`)
Uses `POST https://api.bodhan.ai/v1/audio/speech` with:
```json
{"model": "indic-speak", "input": "<translation>", "voice": "Kavya", "instructions": "{\"lang\": \"hi\"}"}
```
The response is a WAV file (PCM16, 24 kHz, mono).

1. **Voices (`assign_voices`):** each diarized speaker gets one distinct voice for the whole video.
   - **User's choice:** each speaker the user picked a voice for in step 3 keeps it. Any speaker left out gets a voice automatically, taken from the voices nobody picked. Two speakers may be given the same voice on purpose.
   - **Before step 2,** the same automatic assignment, with nothing chosen, is returned as `suggested_voices` (`tts.suggest_voices`), except that a speaker whose gender is `unknown` gets `null`: the user has to pick. If the user doesn't, synthesis still gives that speaker an automatic voice (as below).
   - **By gender (`genders` = the run's `diarization.json`):** a speaker of known gender gets a distinct unused voice of that gender, the target language's own first, then other languages' voices of that gender; a voice is reused only when all of that gender are taken. Speakers of unknown gender, and runs from before gender detection, get the order below from the voices left over.
   - **Re-dubbing:** each chunk's previous `tts_error`, `tts_voice`, `tts_style`, `tts_text` and `tts_duration` are cleared, and `tts_file` set to null, for all chunks before the first request. With `reuse=True` (the studio flow only; this pipeline always redoes everything), a chunk whose clip still exists and was made from the same text with the same voice and style (`tts_text` and `tts_style`, stored per chunk; a clip from before `tts_text` was stored counts as made from the current text) is kept and not requested again. `progress()` is called once then, and again after every chunk with a translation, so the UI can show which segments have speech.
   - **Order:** the target language's own voices come first, alternating female and male. For Hindi that's Kavya → Amit → Suhani.
   - **More speakers than voices:** every other voice is used next, in table order. Any voice can read any language.
   - **English target:** there are no English-recorded voices, so it uses the Hindi pool (`FALLBACK_LANG`).
   - A speaker whose gender is unknown (or a run from before gender detection) may get a voice of the other gender.
2. **Language:** `instructions` = `{"lang": <target_language>}`. No style is sent here, so every voice gives its neutral reading. (`synthesize_chunks` takes an optional `style`, one of `tts.STYLES`, added to `instructions`; only the studio flow passes one.)
3. **One request per chunk, one at a time:** the input is the chunk's `translation`. Chunks are at most 20 s of source speech, which fits the API's "a sentence or two, about 30 s" guidance. Chunks without a translation are skipped.
4. **Errors and retries:**
   - **Retries:** 429, 5xx and network errors are retried exactly like ASR (5 retries, waits of 5–60 s, `Retry-After` honoured up to 300 s).
   - **Fails the whole job:** 401, 402 or 403. `chunks.json` is still written with the clips made so far.
   - **Fails only that chunk:** any other error, or a 200 whose body isn't a WAV. The chunk gets a `tts_error`.
5. **Output:** `tts/<id>.wav` (zero-padded id, the same numbering as `chunks/`). Each chunk gains:
   - `tts_file`: the relative path, or `null`;
   - `tts_voice`;
   - `tts_style`: the style the clip was made with (`null` for neutral);
   - `tts_duration`: seconds of generated speech. Comparing it with `end - start`, the chunk's slot in the video, shows where the dub would overrun.
   `chunks.json` is rewritten.

Voices table (female / male): as Prastuti/Ankur, bn Ishita/Sourav, brx Gwrbw/Sansuma, doi Preeti/Sham, gu Dhara/Parth, hi Kavya, Suhani/Amit, kn Deepika/Adarsh, kok Anjali/Sandeep, ks Zoon/Ishfaq, mai Vaidehi/Madhukar, ml Lakshmi/Kiran, mni Thoibi/Chaoba, mr Anagha/Chinmay, ne Srijana/Sagar, or Itishree/Akash, pa Kaur/Manpreet, sa Bharati/Aryaman, sat Phulmani/Sibu, sd Moomal/Rano, ta Anitha/Arun, te Sravani/Vamsi, ur Saba/Zaid. Every translation target language (23) is also a TTS language.

### 9. Dubbing (status `dubbing`, `dubbing.build_dub`)
Turns the per-chunk TTS clips into a dubbed soundtrack and video. (The final mix and mux are in `_mix_and_mux`, which the studio flow's speed-up-only `build_speed_dub` also uses; see [pipeline_final.md](pipeline_final.md). Behaviour here is unchanged.) It works only from files already on disk (`tts/<id>.wav`, `chunks.json`, `vocals_16k.wav`, `bg_noise.wav`) and makes **no API requests**, so it can be re-run with other settings from the debug panel. Everything uses numpy, the `wave` module and the bundled ffmpeg, so there are no new dependencies.

All fitting settings are in `FitParams` in [backend/dubbing.py](backend/dubbing.py):

| Param | Default | Meaning |
|---|---|---|
| `silence_db` | -35 dB | TTS frames this far below the clip's 95th-percentile level are silent |
| `min_gap` | 0.1 s | Silent stretches at least this long are pauses, **including gaps between words** |
| `compress_factor` | 4× | A pause can shrink to 1/4 of its length … |
| `compress_max_cut` | 0.3 s | … but loses at most 300 ms |
| `borrow_max` | 1.0 s | A chunk may run at most this far into the silence after / before its slot |
| `speed_quantile` | 0.95 | The global speed is this quantile of the speeds chunks need. 1.0 means the highest; at 0.95 the few chunks above it get extra speed of their own |
| `max_speed` | 2.0× | Cap on the global and per-chunk speed-up. Beyond it the clip is cut |
| `stretch_power` | 2 | In clips that end early, each pause grows by `k · p^power`. 2 means quadratic |
| `stretch_max_pause` | 1.5 s | Stretching never takes a pause beyond this |
| `segment_speed` | false | Use a speed per chunk (step 3b) instead of one global speed. Off in the pipeline; a debug-panel toggle. When on, `speed_quantile` and `max_speed` are unused |
| `seg_max_speed` | 1.5× | Segment mode: no chunk is sped up beyond this. Whatever still doesn't fit is cut |
| `seg_step` | 0.1× | Segment mode: neighbouring chunks' speeds differ by at most this |
| `seg_spread` | 0.3× | Segment mode: every chunk's speed is within this of the fastest chunk |
| `merge_gap` | 1.0 s | Consecutive chunks of **the same speaker** whose gap is less than this are fitted as **one unit** (step 3). 0 turns merging off |

**Presets** (`PRESETS`, loadable from the debug panel):

| Preset | Values |
|---|---|
| **baseline (2026-10-20)** | The defaults before tuning: `speed_quantile` 1.0, `min_gap` 0.05, `merge_gap` 0 (no merging), everything else as in the table above. Saved before the defaults changed to 0.95 and 0.1 |

**1. Analyse each stored clip (`_analyse`).**
- Compute 10 ms-frame RMS of the TTS audio, smoothed over 30 ms.
- Frames below the `silence_db` threshold are silent.
- Leading and trailing silence is trimmed, always.
- Each internal silent stretch of at least `min_gap` is a pause. The clip becomes speech pieces with resizable pauses between them.
- `compressible` is the total each pause could lose: `min(compress_max_cut, p · (1 − 1/compress_factor))`.
- `trimmed` is the edge silence removed.

**2. Loudness (per chunk).** Each chunk's analysed clip (speech pieces joined with its own pauses) is scaled so its speech level (95th-percentile frame RMS) matches the original vocals in that chunk's slot (`vocals_16k.wav`). The gain is clamped to `GAIN_RANGE` (0.25–4×). The dub then sits at the original speaker's level against the background. This happens before merging, so each chunk in a unit keeps its own level.

**3. Fitting units (`_units`, `_merge`).**
- Walking the chunks in timeline order, a chunk joins the previous unit when all of these hold:
  - both have a clip;
  - they're the **same speaker**;
  - the gap from the unit's end to the chunk's start is **less than `merge_gap`** (1 s).
- Otherwise it starts a new unit. A chunk without a clip (no TTS, or the analysis failed) is a unit of its own, isn't fitted, and breaks a run.
- **Merged clip:** a unit's chunk clips (gain applied) are joined in order. Between two chunks goes a pause of the original gap, at least `min_gap`. It's an ordinary pause, so it can be compressed and stretched like any other.
- From here on, a unit is fitted exactly as a single chunk used to be, and a unit of one chunk behaves as before.

**4. Borrowable silence (`_borrowable`).** A unit may extend into the gap after and before its slot, at most `borrow_max` on each side.
- A gap between two units is split in half, so neighbours never collide. A chunk without a clip is a unit of its own here, so nothing borrows into its slot.
- The gap before the first unit and after the last one belong to that unit entirely.

**5. One global speed.**
- Each unit needs `needed = (length − compressible) / (slot + borrowable before + after)`.
- The global speed `S` is the `speed_quantile` of these (by default the highest), clamped to `[1, max_speed]`.
- **Every** unit is sped up by `S`, so the speaking rate is the same across the video.

**5b. Segment-wise speed (`segment_speed`, `_segment_speeds`).** Replaces step 5 when the toggle is on. Everything here works on units; "chunk" below means a fitting unit.
- **Target per chunk:** `max(needed, min(natural, 1))`, capped at `seg_max_speed`. `natural = length / slot` is the speed at which the clip, with its own pauses, exactly fills its slot.
  - A chunk that needs more than 1× aims for `needed`.
  - A chunk whose clip is shorter than its slot slows down to `natural` (below 1×).
  - Any other chunk aims for 1× and fits by compressing pauses and borrowing silence.
- **Constraints,** applied by only raising speeds, never lowering them:
  1. Every speed is raised to at least `fastest − seg_spread`.
  2. A forward and a backward pass raise each speed to at least its neighbour's minus `seg_step`. Chunks without a clip are skipped, so neighbours are the adjacent fitted chunks in timeline order.
- Raising never goes past the fastest speed, so nothing exceeds `seg_max_speed`. A raised chunk ends up shorter than its slot and is filled by pause stretching and end padding, as in step 6.
- In step 6 each chunk uses its own speed with **no extra per-chunk speed-up**. A clip that still doesn't fit (its `needed` was above `seg_max_speed`) is cut.

**6. Fit each unit (`_render`).** The slot is the unit's span: first chunk's `start` to last chunk's `end`. The clip should be `S · slot` long *before* speeding up.
- **Too long:**
  1. Compress pauses, proportionally to each one's room, up to the limits above.
  2. If it still overruns at speed `S`, borrow silence: after the slot first, then before it.
  3. Only if `S` was capped below what this unit needs, speed this unit up further, up to `max_speed`.
  4. Anything still left over is cut with a 30 ms fade.
- **Too short** (most clips once `S` is set by the longest one): stretch pauses with `added = k · p^stretch_power`.
  - The single `k` is solved by bisection so the clip exactly fills the slot. Each pause is capped at `stretch_max_pause`.
  - With the quadratic, short gaps between words barely move and longer pauses absorb most of the time.
  - If every pause hits its cap (or there are no pauses), the rest is padded with silence at the end.
- **Then** apply ffmpeg `atempo` at the clip's speed (pitch is kept; chains are split into stages of 0.5–2.0) and pad or trim to exactly the window: the slot plus any borrowed silence.
- **Placement:** the clip starts at the unit's `start − borrowed_before`.

**7. Timeline and sample rates.**
- Fitted units are saved to `dub/<id>.wav` (24 kHz mono, named by the unit's **first** chunk id; old files in `dub/` are removed first). Each is placed at the unit's `start − borrowed_before` on a silent 24 kHz track the length of the video.
- The track is resampled with ffmpeg to **44.1 kHz** and duplicated to **stereo**, which matches `bg_noise.wav`. That's saved as `dubbed_vocals.wav`.
- **Mix:** `bg_noise.wav` (decoded by ffmpeg to 44.1 kHz stereo) is added. If the mix would clip, the whole mix is scaled down rather than clipped. Saved as `dubbed_audio.wav`. **Original vocals outside the segments:** `vocals.wav` (44.1 kHz stereo) is also added at `GAP_GAIN` (1.0; 0 turns it off) wherever no segment is, so laughter, cheers and reactions that Demucs put in the vocals stem aren't lost. The mask (`_gap_mask`) is 0 inside every chunk's `cut_start`..`cut_end` widened by `GAP_GUARD` (0.05 s) and 1 elsewhere, faded over `GAP_FADE` (0.05 s). The span counts even where a dub clip ends early, so the original speech never plays in the silence it leaves. Laughter inside a segment's span (one speaker's turns merged across gaps under 4 s) is still lost, and original speech that diarization dropped (turns under 0.3 s, silent turns) can come through. `dubbed_vocals.wav` stays the dub alone.

**8. Video (`dubbed.mp4`).** ffmpeg copies the input video stream unchanged and adds two AAC audio tracks:
- track 0, titled **Translated**, is the default, so players that play only one track (browsers, most phone players) play the dub;
- track 1, titled **Original**, is the input's audio (left out if the input has none).

Video players such as VLC can switch between them.

**9. Recorded per chunk** in `chunks.json` as `dub`:
```json
{"tts_seconds": 13.8, "edge_silence_trimmed": 0.4, "slot_seconds": 9.3, "pause_count": 21,
 "pauses_before": 1.94, "pauses_after": 0.9, "stretch_k": null, "borrowed_before": 0.0, "borrowed_after": 0.6,
 "speed": 1.45, "end_pad": 0.0, "cut": 0.0, "needed_speed": 1.38, "unit": 7, "unit_chunks": 2, "unit_start": 41.2, "gain": 2.3}
```
Everything except `gain` describes the chunk's **unit**, and is repeated on each chunk of a merged unit. `unit` is the first chunk's id, `unit_chunks` how many chunks it has, and `unit_start` where its slot starts. `tts_seconds`, `edge_silence_trimmed`, `slot_seconds` and the pause figures are for the whole unit (the pauses include the gaps between its chunks). `gain` is the chunk's own. `stretch_k` is set only when pauses were stretched. If fitting fails, every chunk of the unit gets a `dub_error`. Chunks without TTS, and anything outside chunks, are silent in the dub track. The background still plays there.

The job's `dub` field summarises this: `speed_mode` (`global` or `segment`), `global_speed` (null in segment mode), `fitted` and `failed` (chunks), `units` (fitted units) and `merged` (units of more than one chunk), then per unit `min_speed_used`, `max_speed_used`, `borrowed`, `padded` (> 0.05 s) and `cut`, and the `params` used.

**10. Debug refit.** From the UI's Debug panel, `POST /debug/refit/{job_id}` re-runs only this stage with edited `FitParams`, from the stored TTS clips.
- Outputs go to `<job>/debug/`: `dub/`, `dubbed_audio.wav`, `dubbed_vocals.wav`, and optionally `dubbed.mp4`. It also writes `params.json` (the params used) and `fit.json` (per-chunk fits and stats).
- The run's own outputs and `chunks.json` are not changed.

### 10. Completion (status `done`)
The job record in `/status` once step 3 finishes. It's the checkpoint record (stage 1c) plus the TTS and dub results. Fields left from the running statuses (`asr_done`, `tts_total`, …) stay in it:
```json
{
  "status": "done",
  "stage": "done",
  "job_id": "<job_id>",
  "language": "hi",
  "target_language": "en",
  "range": [12.0, 95.5],
  "elapsed_seconds": 12.34,
  "diarization_seconds": 20.1,
  "asr_seconds": 25.3,
  "asr_failed": 0,
  "translation_seconds": 14.2,
  "translation_failed": 0,
  "translation_requests": 3,
  "translation_rate_limits": {"X-Ratelimit-Api_key-Limit-Requests": "...", "X-Ratelimit-Api_key-Limit-Max_parallel_requests": "..."},
  "tts_seconds": 95.0,
  "tts_failed": 0,
  "tts_voices": {"1": "Kavya", "2": "Amit"},
  "dub_seconds": 6.8,
  "dub": {"speed_mode": "global", "global_speed": 1.45, "fitted": 40, "failed": 0, "units": 33, "merged": 6, "min_speed_used": 1.45, "max_speed_used": 1.45, "borrowed": 6, "padded": 3, "cut": 0, "params": {...}},
  "dubbed_audio_url": "/download/<job_id>/dubbed_audio",
  "dubbed_vocals_url": "/download/<job_id>/dubbed_vocals",
  "dubbed_video_url": "/download/<job_id>/dubbed_video",
  "input_url": "/download/<job_id>/input",
  "vocals_url": "/download/<job_id>/vocals",
  "bg_noise_url": "/download/<job_id>/bg_noise",
  "diarization_url": "/download/<job_id>/diarization",
  "chunks_url": "/download/<job_id>/chunks",
  "pauses_url": "/download/<job_id>/pauses",
  "num_speakers": 2,
  "speakers": [ ... ],
  "suggested_voices": { ... },
  "chunks": [ ... ]
}
```
On any exception in a step, the record's status becomes `error` with `error: "<msg>"`. The rest of the record, including `stage`, is kept, so the UI can offer the failed step again. The endpoint that started the step has already returned, so the error shows up only in `/status`.

## Other endpoints

| Endpoint | Behaviour |
|---|---|
| `GET /languages` | `{"asr": [{"code": "hi", "name": "Hindi"}, ...], "translation": [...]}`: the spoken languages ASR accepts, and the translation targets. The UI builds both dropdowns from this |
| `GET /tts-options` | `{"voices": {"hi": {"female": ["Kavya", "Suhani"], "male": ["Amit"]}, ...}, "fallback_lang": "hi"}`. The UI builds the voice dropdowns from this |
| `POST /translate/{job_id}` | Step 2. See stage 1d |
| `POST /continue/{job_id}` | Step 3. See stage 1e |
| `GET /checkpoints` | Up to 30 jobs with a checkpoint on disk (`meta.json` + `chunks.json`), newest first: `[{job_id, modified, language, target_language, range, stage, chunks}]`. Works after a restart |
| `GET /checkpoint/{job_id}` | Loads a job from its checkpoint and returns its record (stage 1c). 404 if there's none |
| `GET /status/{job_id}` | Returns the in-memory job record, or 404 if the ID is unknown (load it with `/checkpoint` first after a restart). Polled by the UI while a step runs |
| `GET /download/{job_id}/{stem}` | `stem` is `input` (the video the pipeline works on: the trimmed `input.mp4` when a portion was picked, otherwise the upload), `vocals`, `bg_noise`, `dubbed_audio` or `dubbed_vocals` (served as `audio/wav`), `dubbed_video` (`dubbed.mp4`, `video/mp4`), or `diarization`, `chunks` or `pauses` (served as `application/json`). Anything else gives 400. A missing file gives 404 |
| `GET /download/{job_id}/tts/{chunk_id}` | The generated speech for one chunk (`tts/<id>.wav`, `audio/wav`), or 404 |
| `GET /debug/jobs` | Up to 20 finished runs that have stored TTS clips, newest first: `[{job_id, modified, chunks}]`. Read from `storage/`, so it works after a restart |
| `GET /debug/job/{job_id}` | A run's `chunks` (with the pipeline's fit), the `defaults` of `FitParams`, `presets` (name → full params), `last_params` (from the last refit, or null), `input_url`, `dubbed_audio_url` and `debug_audio_url` |
| `POST /debug/refit/{job_id}` | Body `{"params": {...partial FitParams}, "write_video": false}`. Re-runs dubbing only, into `<job>/debug/`, with no API calls. Returns `stats`, `seconds`, `chunks` (with the new `dub` fits) and `dubbed_audio_url`/`dubbed_video_url` (cache-busted) |
| `GET /debug/file/{job_id}/{name}` | A file from `<job>/debug/`: `dubbed_audio.wav`, `dubbed_vocals.wav`, `dubbed.mp4`, `fit.json` or `params.json` |
| `/` | Static mount of `ui/` (`index.html`). Registered last so the API routes take priority |

## Legacy UI ([ui/legacy.html](ui/legacy.html), at `/legacy.html`)
- Pick a video and it plays on the **left** straight away from a local object URL. When a job is loaded from a checkpoint or the Debug panel, or a portion was trimmed, the video comes from the server instead (`/download/<job>/input`).
- **Two language dropdowns**, both filled from `/languages` with no default: "Video language" (spoken language) and "Translate to" (target language). "Upload & Transcribe" stays disabled until a video and both languages are chosen, while a step of the shown job is running, and while the portion is invalid.
- **Portion to dub** (shown once a file is picked): "from" / "to" in seconds, each with a "Set to current time" button, plus "Whole video". It defaults to the whole video. The end must be at least 0.5 s after the start. Only a real portion is sent (`range_start`, `range_end`); the whole video sends neither.
- **Three columns:** the video, **Original** subtitles and **Translated** subtitles. On screens narrower than 1000 px they stack.
- **Progress:** the UI polls `/status/<job>` every second while a step runs. The status line names the running stage, and during ASR, translation and TTS a progress bar shows `done / total` segments. Rows are updated in place, so scrolling and the highlighted row are kept.
- **Step 1:** "Upload & Transcribe" sends the file, both languages and the portion to `/upload`. The file input is then cleared (pick the file again for another run).
  - With a portion, the video switches to the server's trimmed copy as soon as it exists, so subtitle times line up.
  - Once chunking is done, the **Original** column shows one row per segment: `Speaker #k [m:ss.s-m:ss.s]`, coloured by speaker, with "(transcribing…)" until its transcript arrives.
  - When ASR finishes (status `transcribed`, the checkpoint), the **panel** below the controls appears:
  - **Translate** button at the top. Nothing is translated until it's pressed, so the transcript can be checked first.
  - **One row per speaker:** a colour swatch matching the subtitles, `Speaker #k`, the chunk count and seconds of speech, and the text of their longest chunk.
  - **▶ Hear** switches to Original audio and plays that speaker's longest chunk, then pauses. Seeking elsewhere cancels it.
  - **Voice dropdown,** pre-filled with `suggested_voices`. Its first group is the target language's voices (Hindi voices for English, which has none of its own), as `Name (female/male)`. A second group lists every other voice, since any voice can read any language. Picks are kept across steps.
- **Step 2:** "Translate" calls `/translate/<job>`. Rows in the **Translated** column show "(translating…)" and fill in as each batch returns. Afterwards the button reads "Translated ✓" and stays disabled.
- **Step 3:** "Generate speech & dub" (enabled once translated) sends the voices to `/continue/<job>`.
  - Each Translated row gets a speech badge: "… speech" while waiting, "✓ speech" (voice in the tooltip) or "✗ speech" (error in the tooltip). The progress bar counts segments with speech.
  - When dubbing finishes, the Translated audio is enabled and the dub links appear.
  - The button then reads "Re-dub with these voices". Pressing it again keeps the translation, and only TTS and dubbing re-run.
  - The dub audio URL is cache-busted, so the new dub plays.
- **Failures:**
  - **Original:** a failed chunk shows "(transcription failed)" in grey.
  - **Translated:** a failed chunk shows "(translation failed)", or "(no transcript)" when ASR failed.
  - The error appears as a tooltip. A failed step shows its error in the status line, and its button is enabled again.
  - A reply that isn't JSON (such as a plain-text "Internal Server Error") is shown as `HTTP <code> <reason> from <path>: <start of the body>`.
- **Checkpoint dropdown + Load** (next to Upload): lists `/checkpoints` (date, short job id, languages, portion, segment count, stage). It's refreshed whenever a step finishes. Loading one:
  - plays the job's video from the server;
  - fills the subtitles and voice panel;
  - enables the next step: Translate for `transcribed`, Generate speech for `translated`, and the dub plus Re-dub for `done`;
  - follows the job's progress if a step is still running.
- **"Now speaking" box:** each subtitle column has one at the top. It follows the video's current time and shows the label plus that column's text in a larger font, like a running subtitle.
- **Syncing:** the matching row is highlighted and scrolled into view in both columns at once. Clicking a row in either column seeks the video to the chunk start.
- **Audio switch** above the video: **Original** / **Translated**. Translated is enabled once dubbing finishes.
  - **How Translated works:** browsers can't reliably select an audio track inside a video file, so the UI doesn't load `dubbed.mp4` for this. It mutes the video and plays `dubbed_audio.wav` in a hidden `<audio>` element kept in sync.
  - **What stays in sync:** play and pause, seeking, playback rate and volume. Any drift over 0.25 s is corrected on each `timeupdate`.
  - **Mute button:** in Translated mode the video's own sound is forced to stay muted, so the video's mute button doesn't silence the dub.
  - Switching back to Original pauses the dub and unmutes the video.
- **Status line:** after step 1, the segment and speaker counts and the separation, diarization and ASR timings. After step 2, the translation timing and request count. After step 3, the TTS and dubbing timings, failure counts and the voice used for each speaker. A job loaded from a checkpoint shows the timings it has on disk.
- **Below the video:** download links for `dubbed.mp4` (both audio tracks), `dubbed_audio.wav` and `dubbed_vocals.wav`, the vocals and background players, and links to `diarization.json`, `chunks.json` and `pauses.json`.
- **Debug button** (next to Upload) opens a panel for tuning dub fitting without new API requests:
  - **Run selector + Load run:** lists finished runs (`/debug/jobs`). Loading one:
    - plays the run's own video from the server, so you don't have to pick the file again;
    - fills both subtitle columns;
    - loads the run's dub audio (or the last debug refit's) into the Translated switch;
    - fills the param inputs with the last refit's params, or the defaults.
  - **Param inputs:** one per `FitParams` field (including `merge_gap`), with hover help: a number input, or a checkbox for `segment_speed`. Inputs that differ from the default are highlighted. "Reset to defaults" restores them, and the **Preset** dropdown fills them from a saved preset such as "baseline (2026-10-20)". Press Refit to hear it.
  - **Refit:** calls `/debug/refit`, switches the audio to Translated with the new dub, refreshes the subtitles, and shows a summary (the global speed, or the per-unit speed range in segment mode; chunks fitted and failed; units and how many are merged; borrowed, padded, cut per unit).
    - **Per-chunk table:** unit (first chunk id and chunk count, for merged units only), slot, TTS length, trimmed edge silence, needed and applied speed, pauses before → after (count), borrowed − / + seconds, stretch `k`, end pad, cut, gain.
    - **Highlighting:** speeds above 1.4×, pads above 0.5 s, and any cut are highlighted.
    - **Merged units:** the numbers in a merged unit's rows are the unit's, repeated on each chunk; only gain is per chunk.
    - **Clicking a row** seeks to 0.3 s before that chunk's unit's dub starts.
  - **"also rebuild dubbed.mp4":** also builds a debug `dubbed.mp4`. Download links appear after the refit.

## On-disk layout per job

```
storage/<job_id>/
├── original.mp4       # the upload as sent, only when a portion was picked
├── input.mp4          # the video the pipeline works on: the upload, or the trimmed portion (re-encoded)
├── meta.json          # checkpoint: languages, video name, portion, step-1 stats, whether translated (+ translation stats)
├── audio.wav          # extracted 44.1 kHz stereo audio
├── vocals.wav         # Demucs vocals stem
├── bg_noise.wav       # sum of drums + bass + other
├── vocals_16k.wav     # vocals, mono 16 kHz (diarization / ASR input)
├── diarization.json   # cleaned speaker turns + detected gender per speaker
├── pauses.json        # every pause >= 0.5 s in the vocals, with durations
├── chunks.json        # checkpoint: ASR chunks with transcripts (+ translation, TTS and fit fields as later steps run)
├── chunks/
│   └── 0000.wav ...   # per-chunk audio sent to the ASR API
├── translation_raw/
│   └── 0001.json ...  # every translation request and its raw response
├── tts/
│   └── 0000.wav ...   # per-chunk speech of the translation, 24 kHz mono (as returned)
├── dub/
│   └── 0000.wav ...   # per fitting unit (named by its first chunk), gain-matched and fitted to its span, 24 kHz mono
├── dubbed_vocals.wav  # all fitted TTS on the video timeline, 44.1 kHz stereo
├── dubbed_audio.wav   # dubbed_vocals + bg_noise + the original vocals outside the segments, 44.1 kHz stereo
├── dubbed.mp4         # input video + Translated (default) and Original audio tracks
└── debug/             # only after a debug refit; the run's own files above are untouched
    ├── dub/ ...           # fitted clips from the last refit
    ├── dubbed_vocals.wav
    ├── dubbed_audio.wav
    ├── dubbed.mp4         # only when "also rebuild dubbed.mp4" was ticked
    ├── params.json        # FitParams of the last refit
    └── fit.json           # per-chunk fits + stats of the last refit
```

## Current limitations and notes
- Steps run in in-process daemon threads. A server restart during a step loses it: the job stays at its last checkpoint, and the step has to be started again (the UI offers it after loading the checkpoint). A step's partial results aren't saved until it finishes.
- Nothing stops a step once started; the UI can only stop following it.
- A portion is re-encoded when trimmed (libx264 CRF 18), so the dubbed video isn't a bit-exact copy of the original's stream. Times in every JSON file are relative to the portion's start.
- Previewing a TTS voice before choosing would cost an API request per preview, so the Voices panel only lets you hear the *original* speakers. Voices are picked by name and gender.
- Jobs live only in memory. After a restart `/status` returns 404, but the files remain in `storage/` and `/download` still works.
- Nothing cleans up `storage/`.
- Jobs created before the diarization stage have no `vocals_16k.wav`, `diarization.json` or `chunks.json`.
- If the diarization model can't be downloaded (no network, or `HF_TOKEN` missing or terms not accepted when the repo needs them), `/upload` fails with HTTP 500 after separation has already finished.
- ASR sends the vocals audio to an outside service (Bodhan) and costs money per second of audio. The API's rate limits aren't documented. Requests are sent one at a time because of this, so ASR on a 10-minute video takes roughly 1–2 minutes.
- Very short chunks (under about 1 s) may come back empty or as junk text.
- The silence threshold is computed once for the whole file. A much quieter speaker, or audible Demucs bleed in the vocals stem, can hide real pauses. `SILENCE_DB` hasn't been tuned.
- Batched translation relies on the model keeping the `[i]` markers. If it merges or reorders sentences across markers, the batch is bisected, which costs extra requests. In the worst case that's about one request per chunk.
- Each batch is translated independently, so there's no context carried across batch boundaries (such as a summary, glossary or the previous batch's text). The API takes only the text to translate, so adding context would mean it gets translated and billed too.
- A translation batch can mix speakers. Each line maps back to its own chunk, so subtitles stay per speaker.
- Translation runs only after ASR finishes and the user presses Translate. Both send one request at a time, so a 10-minute video spends a few minutes in ASR plus translation. Translation progress arrives per batch (up to 30 segments), not per segment.
- TTS adds one request per chunk, also one at a time, so it's the slowest API stage. Roughly 40–80 requests for a 10-minute video.
- Voices follow each speaker's detected gender, which can be wrong. A speaker of unknown gender (or a job from before gender detection) may get a voice of the other gender if the user doesn't pick one.
- **The global speed is set by the hardest chunk.** With `speed_quantile = 1.0`, one long translation in a short slot speeds up the whole video. Lowering the quantile (for example to 0.9) lets the outliers get extra per-chunk speed instead.
  - For reference, the earlier per-chunk strategy's first full run (13 chunks, English → Hindi) had raw TTS a median **1.41×** longer than its slot, with speeds from 0.85× to 1.96×.
  - Speech sounds rushed above about 1.4×.
- Pause stretching can make delivery sound halting in chunks much shorter than their slot, because long pauses absorb most of the extra time. `stretch_power` and `stretch_max_pause` control this.
- Each TTS request is generated independently, so the same voice can come back at a noticeably different pitch from chunk to chunk. In run `be35…` (one voice, Amit), raw clip medians ranged from 138.7 to 172.7 Hz, about 4 semitones. Fitting doesn't change pitch (`atempo` keeps it), and nothing corrects these differences.
- Dubbed speech is aligned per fitting unit, not per word, so lip sync within a unit isn't attempted. Within a merged unit, where one chunk's speech ends and the next starts can shift, since the gap between them is resized like any other pause.
- Only same-speaker chunks are merged. Chunks of different speakers less than 1 s apart are still fitted separately, each limited to half the gap between them.
- Speech outside chunks isn't dubbed. That includes segments dropped as too short (under 0.3 s) or as interjections, and chunks whose ASR, translation or TTS failed. Those regions have background only.
- `bg_noise.wav` is Demucs's estimate, so faint traces of the original voice can remain under the dub.
- `dubbed.mp4` copies the input's video stream into an MP4. Inputs with codecs MP4 can't hold may fail at this step.

## Planned (not implemented)
[ideas.md](ideas.md) describes the next stages. Per-chunk translation is now done (stage 7). Still planned:
- translation units that let one output sentence span several chunks, with time slots from the first to the last chunk;
- passing context (summary, glossary, previous unit) between units;
- finer timing than one slot per chunk, for example word-level alignment or lip sync.
