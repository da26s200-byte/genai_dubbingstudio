# Pipeline (final flow)

Living description of the **studio flow**: the `/v2` API ([backend/studio.py](backend/studio.py)) and the UI at `/` ([ui/index.html](ui/index.html)). Update this file whenever that flow changes.

The older full pipeline (translation, TTS, dubbing, debug refit) still runs unchanged. Its UI is at `/legacy.html`, and it's documented in [pipeline.md](pipeline.md). This flow reuses that pipeline's components, so stage details (separation, diarization rules, chunking thresholds, ASR retries) are described there.

_Last updated: 2026-10-21 (first version: upload → diarize, then ASR on request with live segments; past runs; deleting runs; batched translation after ASR; dub step: TTS with picked voices, speed-up only; fitting strategies vanilla / merged / banded and Refit; TTS speaking style. 2026-10-22: lip-sync step; merging only within a speaker; banded floor 0.2, gaps restored before pauses are stretched, `banded_fine`; per-segment `duration` includes stretched pauses; speed capped at 1.65×)_

## Overview

```
upload (+ spoken language, optional portion)
   │  background
   ▼
(trim) ─► audio.wav ─► Demucs (vocals / bg_noise) ─► pyannote diarization ─► chunking
   ▼
stage "diarized": run.json saved, speaker segments shown         ◄── waits for the user
   │  user picks a target language (or "No translation") and presses Transcribe
   ▼
ASR, one segment at a time ─► each transcript published the moment it returns
   ▼
stage "transcribed": run.json updated
   │  automatically, if a target was picked
   ▼
translation in batches (≤ 30 segments / 4000 chars) ─► each batch published as it returns
   ▼
stage "translated": run.json updated
   │  user picks a voice per speaker and presses Dub
   ▼
TTS, one segment at a time ─► each clip (and the speed-up it needs) published as it returns
   ▼
speed-up only: clip sped up to fit its slot, never slowed or cut ─► placed at segment start ─► mixed with bg_noise
   ▼
stage "dubbed": dubbed_audio.wav, dubbed.mp4 (dub as the default track, original as the second), run.json updated
```

- **Three user-started steps.** Uploading runs everything up to diarization and stops. Nothing is transcribed until the user asks. Translation, if a target was picked, follows ASR in the same step. The dub is the third step, started from a translated run.
- **Live results.** Each step runs in a background thread and the UI polls the run about every 0.8 s. During ASR, every segment's text is in the record as soon as its request returns. During translation, every batch's translations are in the record as soon as that batch returns.
- **Past runs are a cache.** Every finished step is saved in the run's folder. Reopening a run loads it from disk and never redoes work.

## Components reused

| What | From |
|---|---|
| Portion cut (`_trim`), audio extraction (`extract_audio`), Demucs separation (`separate`) | [backend/main.py](backend/main.py), passed in through `studio.configure(...)` |
| Diarization + cleanup (`diarize_vocals`), pauses and chunking (`make_chunks`) | [backend/diarization.py](backend/diarization.py) |
| ASR (`transcribe_chunks`, with its per-chunk `progress` callback), the language list, keys | [backend/asr.py](backend/asr.py) |
| Batched translation (`translate_chunks`, with its per-batch `progress` callback), the target language list | [backend/translate.py](backend/translate.py), unchanged |
| TTS (`synthesize_chunks`, per-segment `progress`), voices (`VOICES`, `assign_voices`, `/tts-options`) | [backend/tts.py](backend/tts.py), unchanged |
| Speed-up-only dub (`build_speed_dub`, fitting strategies `STRATEGIES`), mix and two-track mux (`_mix_and_mux`, shared with the legacy `build_dub`) | [backend/dubbing.py](backend/dubbing.py) |
| Downloads (`/download/{id}/input`, `vocals`, `chunks`, …) | the existing endpoints in main.py; run ids are job ids |

## Steps

### 1. Upload and diarize (`POST /v2/runs`)
- **Form fields:**
  - `file` (the video);
  - `language`, the spoken language, required, a code from `/languages` → `asr`;
  - `range_start` / `range_end` (seconds), optional: the portion to process. A missing end means to the end of the video.
- **Errors:** 400 for an unknown language or an end that isn't after the start. 500 if the ASR key is missing (checked now rather than after diarization).
- **Saving:** creates `storage/<run_id>/`. The upload is saved as `input<ext>`, or as `original<ext>` when a portion is given.
- **Returns at once** with status `uploaded`. In the background (`_diarize_step`), with the status at each stage:

| Status | What happens |
|---|---|
| `trimming` | only with a portion: `ffmpeg -ss … -t …`, re-encoded to `input.mp4` (exact cut). All times from here on are relative to the portion |
| `extracting_audio` | `audio.wav` (44.1 kHz stereo). `input_url` is added to the record from here on |
| `separating` | Demucs → `vocals.wav`, `bg_noise.wav` |
| `diarizing` | pyannote on `vocals_16k.wav` → cleaned turns → `diarization.json` |
| `chunking` | pauses → `pauses.json`; single-speaker segments of at most 20 s of audio including padding (`MAX_AUDIO`; 19.7 s of speech) → `chunks.json` (text `null`) |
| **`diarized`** | `run.json` written; the record now has `speakers` and `segments`. **Stops here** |

### 2. Transcribe, then translate (`POST /v2/runs/{id}/transcribe`)
- **Body:** `{"target_language": "hi"}`, or `null` / no body for transcription only. The code must be one of the 23 translation languages (`translate.LANGUAGES`).
- **Errors:** 404 for an unknown run, 400 for an unknown target, 500 if the translation key is missing (checked up front, unless the target equals the spoken language), 409 while a step is running.
- A run that's already transcribed (or translated) is returned as it is, with no requests.
- The record's `target_language` / `target_language_name` are set at once, so the UI can say that translation follows.
- Otherwise the status becomes `transcribing` and `_asr_step` runs in the background:
  1. Every segment's `text` is reset to `null` (a retry after a failed attempt starts clean).
  2. `asr.transcribe_chunks(..., progress=report)` cuts `chunks/<id>.wav` and sends one request at a time (see pipeline.md, stage 6, for retries and fatal errors).
  3. **After every segment,** `report()` replaces the record's `segments` and `asr_done`. The next poll shows that text.
  4. At the end, `chunks.json` holds the transcripts. `run.json` gets `stage: "transcribed"`, `asr_failed`, the ASR timing and the `target_language`. Without a target, the status becomes `transcribed` and the step ends.
  5. **With a target,** the status becomes `translating` and `_translate_step` runs in the same thread (below).
- **Failures:**
  - A segment whose request fails gets `error` (shown as "Transcription failed").
  - A fatal error (bad key, no credit) sets status `error` with `failed_at: "transcribing"`. The stage stays `diarized`, so the UI offers "Retry transcription".

### 3. Translation (`_translate_step`; also `POST /v2/runs/{id}/translate`)
The same batching as the legacy pipeline: `translate.translate_chunks` (see pipeline.md, stage 7, for the request format, markers, bisecting and retries).
1. Every segment's `translation` / `translation_error` is cleared (a retry starts clean). The record gets `translate_done: 0` and `translate_total` = segments with non-empty text. Segments whose ASR failed or came back empty are skipped.
2. Consecutive segments are packed into batches of at most 30 segments and 4000 characters, one request at a time. **After every batch,** `report()` replaces the record's `segments` and `translate_done`, so the next poll shows that batch's translations.
3. If the target equals the spoken language, the text is copied with no requests.
4. At the end, `chunks.json` holds `translation` per segment. `run.json` gets `stage: "translated"`, `translation_failed`, `translation_requests` and the translation timing, and the status becomes `translated`.
- **Failures:**
  - A segment whose batch fails, even after splitting, gets `translation_error` (shown as "Translation failed").
  - A fatal error (bad key, unsupported language) sets status `error` with `failed_at: "translating"`. The transcripts are already saved and the stage stays `transcribed`, so the UI offers "Retry translation".
- **`POST /v2/runs/{id}/translate`** runs this step alone on a `transcribed` run: to retry, or to translate a run transcribed without a target. Body `{"target_language": code}`; it defaults to the run's saved target. Errors: 404 unknown run, 403 earlier (legacy) job, 409 if not yet transcribed or a step is running, 400 / 500 as above. A translated run is returned as it is.

### 4. Dub (`POST /v2/runs/{id}/dub`)
- **Body:** `{"voices": {"1": "Kavya", "2": "Amit"}, "strategy": "merged", "style": "news"}`. `style` is one of the API's 14 speaking styles (`tts.STYLES`, also in `/tts-options` as `styles`): `news`, `AIR style news`, `TV style news`, `educational lecture`, `single person narration audiobook`, `children's stories`, `advertisements`, `Customer Care`, `happy`, `sad`, `anger`, `fear`, `surprise`, `disgust`. Null or missing = the neutral reading (no style sent). One style for the whole dub. Speakers left out get a voice automatically (`tts.assign_voices`: the target language's voices first, all distinct). The strategy defaults to the run's last one, else `vanilla`.
- **Errors:** 404 unknown run, 403 earlier (legacy) job, 409 if not `translated` / `dubbed` or a step is running, 400 for an unknown voice, speaker, strategy or style, 500 if the TTS key is missing.
- **A dubbed run can be dubbed again** (e.g. other voices): TTS and the dub are redone. The stage stays `dubbed` meanwhile.
- **In the background (`_dub_step`):**
  1. **Status `synthesizing`:** `tts.synthesize_chunks` clears earlier TTS results, then reads each segment's translation aloud, one request at a time, into `tts/<id>.wav`. `instructions` is `{"lang": <target>}`, plus `"style"` when one was picked. **After every segment,** `report()` replaces `segments` and `tts_done` / `tts_total`. Each segment then has `tts`, `tts_voice` and `tts_duration`, so the UI shows the speed-up it will need right away.
  2. **Status `dubbing`:** `_fit_step` → `dubbing.build_speed_dub(..., strategy)` (no API requests):
     - **Per clip:** `slot = end − start`, `tts_duration` = the **whole clip as returned** (no edge-silence trimming). **Loudness** is matched to the original speaker in the slot (95th-percentile frame RMS of `vocals_16k.wav` vs the clip, gain clamped to 0.25–4). **Vanilla speed** = `max(1, tts_duration / slot)`, no cap.
     - **Fitting units** come from the strategy (below). Each unit's audio is its clips with the **original gaps between them as silence**; it is sped up with ffmpeg `atempo` by `max(1, unit length / unit span)`, where the span runs from its first segment's start to its last one's end, **capped at 1.65×** (`MAX_SPEED`, every strategy). A unit that needs more runs past its span (into the next unit, which still starts at its own time). Never slowed down, never cut, no pause compression or borrowing (only `banded` / `banded_fine` change pauses, by stretching them).
     - Each unit is written to `dub/<first id>.wav` and added to the track at its first segment's `start`.
     - `chunk["dub"] = {slot, tts_duration, vanilla_speed, speed, duration, gain, unit, unit_size}` (`speed` is the unit's, applied after the cap; `vanilla_speed` and `needed_speed` are uncapped; `unit` its first segment's id), or `dub_error`. `duration` is the segment's length in the dub, including the silence added inside its own pauses. `banded` / `banded_fine` add `needed_speed` (the unit's speed before the floor), `stretched` (all seconds added to the unit: restored gaps plus stretched pauses), `restored` (the gaps' part of it) and `end_gap` (seconds still short of the span).
   - **Strategies** (`dubbing.STRATEGIES`, listed by `GET /v2/dub-strategies` as `[{key, description}]`):

     | Strategy | Units |
     |---|---|
     | `vanilla` | every segment on its own, so `speed` = its vanilla speed (at most 1.65×) |
     | `merged` | after vanilla, **chains of neighbours less than 0.8 s apart** (`MERGE_GAP`, end of one to start of the next) **of the same speaker** become one block **if any of them has a vanilla speed above 1.0×**. Chains where everything fits stay as single segments, exactly as in vanilla. A segment without a clip, or a speaker change, breaks a chain |
     | `banded` | the `merged` units, then a **speed floor**: every unit gets `max(its needed speed, fastest unit's needed speed − 0.2)` (`BAND`; the fastest counted as at most 1.65×, so the floor is at most 1.45×), then the 1.65× cap, so the pace stays even across the video. A unit that ends before its span (sped up beyond what it needs, or its speech is shorter than the span) is filled in two steps. **1.** The gaps between its segments, shrunk by the speed-up, get back their **original length** (silence added in each gap's middle; scaled down evenly if that would overshoot the span). **2.** Its **pauses of ≥ 0.5 s** (`STRETCH_PAUSE`) in that audio are stretched: a pause of length `x` grows by `k·x²`, with one `k` per unit solved (bisection) so the unit fills its span, each pause capped at **1.5 s** (`STRETCH_MAX`). If the capped pauses can't fill it, the rest stays as silence at the end. Pauses are 10 ms frames below the clip's 95th-percentile level − 35 dB (`PAUSE_DB`), not counting edge silence; the restored gaps inside a merged block count as pauses too. Silence is inserted in the middle of each pause |
     | `banded_fine` | `banded`, but pauses of **≥ 0.25 s** (`STRETCH_PAUSE_FINE`) are stretched, so single sentences without long pauses can fill their span too |

     A merged block can use its members' spare time and the gaps between them, so an overrunning segment next to a short one needs less speed-up; every segment in the block gets the block's speed.
  3. **Mix:** the 24 kHz track → 44.1 kHz stereo, plus `bg_noise.wav`, scaled down if it would clip → `dubbed_vocals.wav`, `dubbed_audio.wav`, and `dubbed.mp4` (video copied, dub as track 1 and the default, original audio as track 2).
  4. `run.json` gets `stage: "dubbed"`, `voices`, `tts_style`, `tts_failed`, `dub` (`strategy`, `speed_floor` (banded / banded_fine only), `fitted`, `failed`, `units`, `merged`, `sped_up`, `min_speed`, `median_speed`, `max_speed`) and the `tts` / `dub` timings. Status `dubbed`.
- **Failures:** a segment whose TTS fails gets `tts_error` ("Speech failed"). A fatal TTS error (bad key, no credit) sets status `error` with `failed_at: "synthesizing"`; the stage is unchanged, so the UI offers "Retry dub".

### 5. Refit (`POST /v2/runs/{id}/refit`)
- **Body:** `{"strategy": "merged"}`. Redoes only stage 2–4 of the dub (`_fit_step`) from the stored `tts/<id>.wav` clips, with **no API requests**: status `dubbing`, then `dubbed` with the new `dub` summary and per-segment `dub`. `dub/` is cleared first, since units change with the strategy.
- **Errors:** 404 unknown run, 403 earlier job, 409 if not `dubbed` or a step is running, 400 for an unknown strategy. A failure sets status `error` with `failed_at: "dubbing"`; the previous dub files may be partly overwritten.

### 6. Lip-sync (`POST /v2/runs/{id}/lipsync`)
- **No body.** For a `dubbed` run with `dubbed.mp4`. Details and test results: [lipsync_plan.md](lipsync_plan.md).
- **Runs outside the app's venv:** each step is `lipsync/run.sh <step> <run dir>`, a subprocess with the LatentSync venv in a systemd scope with **MemoryMax 12 GB** (`LIPSYNC_MEM_MAX`), on the first GPU with **no other compute processes and ≥ 8 GB free**. If there is none, the step fails with "no free GPU".
- **One lip-sync at a time across the app** (`_lipsync_slot`); a run waiting for it has status `lipsync_queued`.
- **In the background (`_lipsync_step`):** clears any earlier lip-sync (`lipsync/`, `lipsynced.mp4`), then:
  1. **Status `lipsync_analysing`:** `lipsync/prepass.py` finds shots, tracks faces (detection on every 2nd frame), scores who is speaking with Light-ASD on the original vocals, matches speakers to faces with the diarization, and writes the **speaking ranges** (≤ 30 s each) to `lipsync/plan.json`.
  2. **Status `lipsyncing`:** `lipsync/worker.py`:
     - **Crops:** for each range, a fixed head crop scaled so the face is about 220 px, and that speaker's dubbed voice alone.
     - **Lip-sync:** LatentSync 1.5 (10 steps, guidance 1.5, DeepCache).
     - **Check:** each synced clip is scored with SyncNet against the same crop unsynced. It's **kept** only if it scores ≥ 3.0 and ≥ 1.5 more; otherwise it's **rejected** and that part keeps the original video. A range where LatentSync finds no face is **skipped**.
     - **Paste-back:** the kept clips are pasted into `dubbed.mp4`'s video at their boxes (feathered edges, 4-frame fades) → `lipsynced.mp4`, with `dubbed.mp4`'s audio tracks copied.
     - **Progress:** `lipsync/progress.json`, written about once a second: `status` (`cropping`, `loading`, `lipsyncing`, `checking`, `compositing`, `done`), `range` / `ranges`, `seconds_done` / `seconds_total` (seconds of video; the current range counts in 16-frame batches) and `eta_s`. The server copies it into the record's **`lipsync_progress`** every 2 s.
  3. `run.json` gets **`lipsync`**: `people`, `speaker_person`, `ranges`, `kept` / `rejected` / `skipped` (range ids), `range_seconds`, `kept_seconds`, `times` (per stage), `peak_ram_mb`, `peak_vram_mb`; plus the `lipsync` timing. Status back to `dubbed`.
- **A new dub or Refit deletes the lip-sync** (`_clear_lipsync` in `_fit_step`), since it no longer matches the audio.
- **Errors:** 404 unknown run, 403 earlier job, 409 if not dubbed or a step is running. A failed step sets status `error` with `failed_at` = the lip-sync status it was in, and the message names the step's log (`lipsync/prepass.log`, `lipsync/worker.log`). Going over the RAM cap kills the step and says so. The dub is untouched.
- **Cost on the test runs (1 GPU):** about 7.4× the video's length when a face is on screen the whole time: pre-pass 0.35×, LatentSync 5.6–5.8 s per synced second, check 0.9×, paste-back 0.1×. Peak RAM ≈ 4–5.5 GB, VRAM ≈ 9.6 GB.

### Delete a run (`DELETE /v2/runs/{id}`)
- **Removes** the run's whole folder in `storage/` (upload, stems, segments, transcripts) and its in-memory record. Returns `{run_id, deleted: true}`.
- **While deleting**, the run's status is `deleting`, which counts as a running status, so no step can start on it.
- **Errors:** 404 for an unknown run, 403 for an earlier (legacy) job, 409 while a step is running, and 500 if the folder can't be removed (the run is then `error`).

## The run record (`GET /v2/runs/{id}`)

From memory while the server knows the run, otherwise loaded from disk (`_load`). Records are replaced, never changed in place, and `version` goes up on every change.

```json
{
  "run_id": "…32 hex…", "version": 57,
  "status": "synthesizing",              // a running status, "diarized", "transcribed", "translated", "dubbed" or "error"
  "stage": "translated",                 // last finished step: null (not yet diarized), "diarized", "transcribed", "translated", "dubbed"
  "name": "interview.mp4", "created": "2026-10-21T14:03:11",
  "language": "hi", "language_name": "Hindi", "range": [12.0, 95.5],
  "legacy": false, "num_speakers": 2,
  "timings": {"separation": 41.2, "diarization": 18.3, "asr": 70.4, "translation": 12.1},
  "asr_failed": 0, "asr_done": 23, "asr_total": 23,
  "target_language": "en", "target_language_name": "English",   // null without translation
  "translation_failed": 0, "translate_done": 22, "translate_total": 22,
  "voices": {"1": "Kavya", "2": "Amit"},  // the last dub's voices, others suggested; {} without a target
  "tts_style": "news",                   // null = neutral
  "tts_failed": 0, "tts_done": 9, "tts_total": 22,
  "dub": {"strategy": "merged", "fitted": 22, "failed": 0, "units": 19, "merged": 3, "sped_up": 7,
          "min_speed": 1.0, "median_speed": 1.0, "max_speed": 1.31},
  "dubbed_audio_url": "/download/<run_id>/dubbed_audio",   // null until dubbed
  "dubbed_video_url": "/download/<run_id>/dubbed_video",
  "input_url": "/download/<run_id>/input",
  "speakers": [{"speaker": 1, "segments": 14, "seconds": 61.3}, …],
  "segments": [{"id": 0, "speaker": 1, "start": 0.52, "end": 7.9, "text": "…" | null, "error": null,
                "translation": "…" | null, "translation_error": null,
                "tts": true, "tts_voice": "Kavya", "tts_duration": 6.2, "tts_error": null,
                "dub": {"slot": 5.0, "tts_duration": 6.2, "vanilla_speed": 1.24, "speed": 1.08, "duration": 5.74,
                        "gain": 0.8, "unit": 3, "unit_size": 2} | null,
                "dub_error": null}, …],
  "error": "…", "failed_at": "separating"   // only after a failure
}
```

`range` is null for the whole video. `segments` are the ASR chunks (the unit the UI shows and ASR transcribes).

## Past runs (`GET /v2/runs`)

- **What's listed:** up to 50 runs, newest first, read from `storage/` (so it works after a restart) plus runs only in memory: still before diarization, or failed there. Each entry: `{run_id, name, created, language, range, status, stage, target_language, segments, num_speakers, legacy}`.
- **Studio runs** are folders with a `run.json`. A run appears there once diarization finishes.
- **Earlier jobs** from the old flow (`meta.json` + `chunks.json` + `diarization.json`) are listed too, as `legacy: true`, named "Earlier job <id>", and already `transcribed`, or `translated` (with their translations shown) when their `meta.json` says so. They open read-only in this UI and can't be deleted or translated here.
- **No restart recovery:** a run interrupted by a server restart before diarization finished isn't saved and won't be listed. An interrupted ASR leaves the run `diarized`, and transcribing again starts from the first segment.

`run.json`:
```json
{"run_id": "…", "name": "interview.mp4", "created": "…", "language": "hi", "range": null,
 "video": "input.mp4", "stage": "translated", "num_speakers": 2, "target_language": "en",
 "timings": {"separation": 41.2, "diarization": 18.3, "asr": 70.4, "translation": 12.1}, "asr_failed": 0,
 "translation_failed": 0, "translation_requests": 1}
```

## UI ([ui/index.html](ui/index.html))

Single self-contained page, no external libraries, with light and dark themes following the system.

- **Top bar:** brand, a step tracker **Upload → Diarize → Transcribe → Translate → Dub**, a link to the legacy UI, and **+ New video**.
- **Step tracker states:** done ✓, running (spinner), waiting for you (filled accent), failed (!).
- **Past runs sidebar:**
  - every run with its name, date, language, segment count, portion and a status pill (Processing / Diarized / Transcribing / Transcribed / Translating / Translated / Generating speech / Mixing dub / Dubbed / Failed);
  - click to open; the open run is highlighted;
  - refreshed when a run changes stage, every 4 s while any run is processing, or with ↻;
  - on narrow screens it slides in from ☰.
- **Upload view:**
  - a drag-and-drop zone; then the video preview and a settings card.
  - **Spoken language** (required), and **Portion to process**: "From" / "To" in seconds, each with "Set to playhead", a bar showing the selection (click it to seek), and "Whole video". The end must be at least 0.5 s after the start.
  - **Upload & diarize** shows upload progress (XHR), then opens the run.
- **Run view, header:** name, language / portion / date, the status pill, **⤓ Dubbed MP4** and **Delete**.
  - **⤓ Dubbed MP4** appears once the run is dubbed and downloads `dubbed_video_url` (with `?v=<dub timing>` so a re-dub isn't served from cache) as `<run name>_<target language>.mp4`. It plays the dub by default; the original audio is the second track. It's disabled while a step runs, since a re-dub rewrites the file.
  - Delete asks for confirmation, then removes the run and returns to the upload view. It's hidden for earlier jobs and disabled while a step runs.
- **Run view, left:**
  - **Video.** Without a portion it plays from the local file at once; with one, from the server's cut once it exists.
  - **Audio switch** (once dubbed): **Original / Dubbed**. In Dubbed mode the video is muted and `dubbed_audio.wav` plays in a hidden `<audio>` kept in sync (play, pause, seek, rate, volume; re-synced when more than 0.25 s off).
  - **Speaker timeline:** one lane per speaker with the segments placed in time, a moving playhead, click a lane to seek, and the segment under the playhead outlined.
  - **Legend:** per speaker, segment count and total speech time.
- **Run view, right:**
  - **Before diarization:** a processing checklist (upload, cut, extract, separate, diarize, segments) with the current stage spinning, and the error if it failed.
  - **From `diarized` on:** the **Speaker segments** list: colour bar, speaker, time range and length per segment. Clicking a row plays from its start, and the row under the playhead is highlighted and scrolled into view.
  - **Action box:**
    - `diarized`: the speaker and segment counts, a **Then translate to** picker ("No translation" or one of the 23 languages; defaults to English, or Hindi for English speech) and **Transcribe & translate · <language> → <target>** (just **Transcribe** with no target).
    - `transcribing`: a progress bar with `done / total`, noting that translation follows.
    - `translating`: ✓ Transcribed with its counts, then a second bar **Translating → <target>** with `done / total`.
    - `translated`: ✓ Transcribed and ✓ Translated, each with count, time and failures, then a **voice picker** (one dropdown per speaker, every voice grouped by its recording language, the target language first, marked F / M; preset to the suggested voices), a **Speaking style** picker (Neutral or one of the 14 styles; preset to the last dub's), a **Fitting** picker (`vanilla` / `merged` / `banded` / `banded_fine`, with the strategy's description below it) and **Dub · <target>**.
    - `synthesizing`: a bar **Generating speech** with `done / total`. `dubbing`: "Fitting and mixing the dub" with a spinner.
    - `dubbed`: ✓ Dubbed · <strategy> (· <style>) with how many segments were sped up, min–max and median speed, merged blocks, failures, and links to `dubbed.mp4` and `dubbed_audio.wav`. The **Fitting** picker with **Refit** (enabled when another strategy is picked; no API requests), and the voice and style pickers with **Dub again** (TTS redone, with the picked strategy). A new style always needs Dub again, since it changes the TTS audio. A **Lip-sync** button (Lip-sync again / Retry lip-sync). Once lip-synced: ✓ Lip-synced with parts kept, synced seconds, parts left as the original, time, and links to `lipsynced.mp4` (open / download).
    - `lipsync_queued` / `lipsync_analysing` / `lipsyncing`: the dub rows, then "Waiting for the GPU" or "Finding who is speaking" (spinner), then a **progress bar** of seconds of video done, labelled with the stage and part ("Lip-syncing part 2 of 6", "Checking…", "Putting the video together") and the time left. The run's pill shows Waiting for GPU / Lip-syncing, then Lip-synced.
    - After a failed dub: the error plus **Retry dub**.
    - `transcribed` (no target, or a failed translation): ✓ Transcribed plus a **Translate to** picker and **Translate** / **Retry translation** with the error. Not for earlier jobs.
    - After a failed transcription: the error plus **Retry transcription**.
  - **Segment text:** "Not transcribed yet" before ASR, a shimmering placeholder while waiting, the transcript the moment it arrives (briefly highlighted), "(no speech recognised)" for empty text, or "Transcription failed" with the error as a tooltip.
  - **Segment translation:** a second line under the transcript (accent colour, left rule). A shimmering placeholder while its batch is pending, the translation the moment its batch arrives (briefly highlighted), or "Translation failed" with the error as a tooltip. Hidden for segments with no text and before translation.
  - **Segment dub line:** "Generating speech…" while pending; then ▶ (plays that segment's TTS clip, before speed-up), the voice, a **speed badge** (`1.00×` green, up to `1.30×` amber, above red) and "TTS 6.2 s → slot 5.0 s". The badge appears as soon as the clip arrives (computed from its length) and is replaced by the applied speed after the mix. In a merged block the line adds "block of N" and, when it differs, "(alone 1.24×)": the speed the segment would need on its own. With `banded` / `banded_fine`, also "(needs 1.10×)" when the floor raised it, "pauses +0.62 s" and "ends 0.30 s early" when the stretch couldn't fill the slot; the summary shows the floor. "Speech failed" / "Dub failed" with the error as a tooltip.
  - **Live updates:** rows are updated in place, so scroll position and highlighting are kept.
- **URL:** `#run=<id>` keeps the open run across reloads.
- **Errors:** non-JSON replies are shown with their HTTP status. Request errors appear as a toast.

## On-disk layout per run

```
storage/<run_id>/
├── original.<ext>     # the upload as sent, only with a portion
├── input.<ext>        # the video the run works on (input.mp4 when trimmed)
├── run.json           # name, language, portion, stage, target, voices, dub summary, timings (written at "diarized", updated after each step)
├── audio.wav, vocals.wav, bg_noise.wav, vocals_16k.wav
├── diarization.json, pauses.json
├── chunks.json        # segments; text filled in by ASR, translation by translation
├── translation_raw/   # every translation request and raw response (no API key)
├── tts/0000.wav …     # TTS clip per segment, as returned
├── dub/0000.wav …     # the clip after speed-up and gain, as placed in the dub
├── dubbed_vocals.wav, dubbed_audio.wav   # dub track alone / mixed with bg_noise (44.1 kHz stereo)
├── dubbed.mp4         # video with the dubbed (default) and the original audio track
├── lipsync/           # plan.json, clips/ (crops, per-range audio, synced clips), clips.json, progress.json, logs, work dirs
├── lipsynced.mp4      # dubbed.mp4 with the kept lip-synced parts pasted in
└── chunks/0000.wav …  # per-segment audio sent to ASR
```

## Limitations
- **Polling, not push:** the UI polls about every 0.8 s, so a transcript shows up within a second of its request returning.
- **One request at a time:** ASR sends one request at a time (the API rate-limits), so segments arrive one by one, a few seconds apart. Translation starts only once ASR has finished, and arrives batch by batch (a short video is usually a single batch).
- **Speed-ups only:** clips are only sped up (per segment, or per merged block). Speeds aren't capped, so a long translation in a short slot can play very fast; a short one leaves silence after it. TTS edge silence counts toward the clip length.
- **TTS one request at a time,** so a long video takes a while; the per-segment progress shows it.
- **One target per run:** re-translating into another language isn't offered; `POST /translate` only acts on a `transcribed` run.
- **No restart recovery:** a server restart during a step loses that step. Partial ASR and translation results aren't saved until each part finishes.
- **Speakers aren't named:** they're numbered 1..n in order of first appearance.
- **Re-encoded portions:** a picked portion is re-encoded (libx264 CRF 18).
