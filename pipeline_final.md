# Pipeline

Living description of the whole current setup. Update this file whenever the pipeline changes. It covers:
- the **studio flow**: the `/v2` API ([backend/studio.py](backend/studio.py)) and the UI at `/` ([ui/index.html](ui/index.html), [ui/m3.html](ui/m3.html)), including lip-sync;
- the **stage details** both flows share (separation, diarization, chunking, ASR, translation, TTS, mix): [Stage details](#stage-details-shared-by-both-flows);
- the older **legacy flow** (`/upload`, `/translate`, `/continue`, debug refit), still served at `/legacy.html`: [Legacy flow](#legacy-flow-legacyhtml).

_Last updated: 2026-10-26: the former `pipeline.md` (legacy flow and shared stage details) merged into this file. Studio flow history: 2026-10-21 (first version: upload → diarize, then ASR on request with live segments; past runs; deleting runs; batched translation after ASR; dub step: TTS with picked voices, speed-up only; fitting strategies vanilla / merged / banded and Refit; TTS speaking style. 2026-10-22: lip-sync step; merging only within a speaker; banded floor 0.2, gaps restored before pauses are stretched, `banded_fine`; per-segment `duration` includes stretched pauses; speed capped at 1.58×; retries keep finished segments and only resend failed or missing ones, `Retry-After` honoured up to 300 s. 2026-10-23: translation check by Gemma 4 31B on OpenRouter after translation (`review.py`), with per-segment revert; TTS reuse also requires the same text (`tts_text`); speed cap lowered to 1.58×; the header download and the player switch to `lipsynced.mp4` once lip-synced; 2026-10-24: YouTube links downloaded first (≤ 720p, ≤ 60 min) and previewed before the run is created, translation batches of ≤ 700 chars; 2026-10-25: redo transcription / translation with outdated markers; the translation check is its own stage with an editable system prompt; fitting strategy `cadence`: TTS edge silence trimmed, pauses aligned to the original speaker's, speed floor 0.3 below the fastest unit; the check no longer asks for a reason per edit; a Debug button in the top bar shows explainers, check reasons and fitting details, off by default; 2026-10-26: `cadence` floor 0.35 below the fastest unit (at least 1.1× when the fastest is above 1.3×), neighbouring units within 0.2×, TTS pause candidates ≥ 0.2 s, matched pauses grow to at most the longer pause + 0.3 s; faces and Light-ASD run at diarization (`lipsync/faces.py` → `faces.json`, reused by the lip-sync pre-pass) and suggest diarization fixes, recorded but not applied while `ASD_APPLY` is off; 2026-10-27: face fixes rewritten as one speaker × person table (split / merge / relabel, pairs ≥ 2.5 s, unclear pieces of a split speaker go to the clear piece before them), `ASD_APPLY` on; 2026-10-28: a YouTube link is checked first (`POST /v2/youtube/info`: title, length, thumbnail) and only the chosen part is downloaded, cut exactly; the 60 min limit applies to that part, `run.json` gets `source_section`; the m3 UI starts the run as soon as the download is ready, with no preview or second cut; the translation check gets each segment's speaker gender and a `wrong_gender` issue; with Debug off the m3 UI also hides the segment check line, **Edit prompt** and the "checked by" summary, the segment ▶ toggles to ⏸ while its clip plays, and once lip-synced the Original mode switches the player back to the original video; a segment's transcript or translation can be edited by hand (pencil on each line), and **one segment** can then be redone alone (its own refresh button: translation if the transcript was edited, speech, a vanilla fit of it alone spliced into the dub, and the lip-sync of its part if the run was lip-synced; [7. Editing a segment](#7-editing-a-segment)); edited segments are never sent to the translation check)_

## Overview

```
upload, or a YouTube link: checked, then only the chosen part downloaded (≤ 720p, ≤ 60 min)  (+ spoken language, optional portion)
   │  background
   ▼
(trim) ─► audio.wav ─► Mel-Band RoFormer (vocals / bg_noise) ─► Nemotron diarization ─► faces + Light-ASD ─► chunking
   ▼
stage "diarized": run.json saved, speaker segments shown         ◄── waits for the user
   │  user picks a target language (or "No translation") and presses Transcribe
   ▼
ASR, one segment at a time ─► each transcript published the moment it returns
   ▼
stage "transcribed": run.json updated
   │  automatically, if a target was picked
   ▼
translation in batches (≤ 30 segments / 700 chars) ─► each batch published as it returns
   ▼
stage "translated": run.json updated
   │  optional, user presses Check translation (own stage; the system prompt can be edited first)
   ▼
translation check (LLM, ≤ 25 segments per request + 2 context each side) ─► edits applied, each window published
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
| Portion cut (`_trim`), audio extraction (`extract_audio`), Mel-Band RoFormer separation (`separate`) | [backend/main.py](backend/main.py), passed in through `studio.configure(...)` |
| Diarization + cleanup (`diarize_vocals`), face-based fixes (`apply_faces`), pauses and chunking (`make_chunks`) | [backend/diarization.py](backend/diarization.py) |
| Faces and Light-ASD at diarization (`faces.py`, using the pre-pass's `analyse`) | [lipsync/faces.py](lipsync/faces.py), [lipsync/prepass.py](lipsync/prepass.py), studio flow only |
| ASR (`transcribe_chunks`, with its per-chunk `progress` callback), the language list, keys | [backend/asr.py](backend/asr.py) |
| Batched translation (`translate_chunks`, with its per-batch `progress` callback), the target language list | [backend/translate.py](backend/translate.py), unchanged |
| Translation check (`review_chunks`, per-window `progress`; `set_translation`) | [backend/review.py](backend/review.py), studio flow only |
| TTS (`synthesize_chunks`, per-segment `progress`), voices (`VOICES`, `assign_voices`, `suggest_voices`, `/tts-options`) | [backend/tts.py](backend/tts.py) |
| Speaker gender (`classify_speakers`, wav2vec2 age/gender model) | [backend/gender.py](backend/gender.py) |
| Speed-up-only dub (`build_speed_dub`, fitting strategies `STRATEGIES`), mix and two-track mux (`_mix_and_mux`, shared with the legacy `build_dub`) | [backend/dubbing.py](backend/dubbing.py) |
| Downloads (`/download/{id}/input`, `vocals`, `chunks`, …) | the existing endpoints in main.py; run ids are job ids |

## Setup at startup

| Item | Value |
|---|---|
| Server | FastAPI app in [backend/main.py](backend/main.py): the legacy endpoints, the studio router (`/v2`, `app.include_router(studio.router)`) and a static mount of `ui/` at `/`, registered last so API routes take priority |
| Storage root | `storage/` at the project root, created if it doesn't exist |
| ffmpeg | The binary that ships with `imageio_ffmpeg` (`get_ffmpeg_exe()`, `FFMPEG_BIN`), so no system ffmpeg is needed. Lip-sync uses the LatentSync venv's own |
| Device | `cuda` if available, otherwise `cpu` (Mel-Band RoFormer and the diarizer both use it) |
| CORS | Fully open (`*` for origins, methods and headers) |
| Records | In memory (legacy `jobs`, studio runs), replaced, never changed in place (`_update`), so a poll can serialise one while a step's thread moves on. Each step runs in a daemon thread; a job or run in a running status can't start another step (409). An exception sets status `error` and the record keeps everything else, including `stage` |
| Separator | `mel_band_roformer` (`melband-roformer-kim-vocals`), loaded from `models/melband-roformer-kim-vocals/` (or `~/.cache/melband-roformer-infer/`) **at server start** in a background thread and reused, with PyTorch SDPA (`flash_attn=True`), bf16/fp16 autocast (the mask estimators' output is cast back to float32 by a forward hook, since `view_as_complex` and the iSTFT don't support bf16), and batched 8 s chunks (`SEPARATOR_BATCH_SIZE = 4`, `num_overlap = 2`). The thread also runs it once on 8 s of noise (one full window), so model load and first-use GPU setup are done before the first video. A request that arrives during the warm-up waits for it (`_separator_lock`). If the warm-up fails, it's logged and the first request loads the model |
| Matmul precision | `torch.set_float32_matmul_precision("high")` at import: float32 matrix multiplies use TF32 on GPUs that support it |
| Diarizer | `nvidia/Nemotron-3-Diarization` (100M parameters, up to 8 speakers), loaded lazily on first use and reused, bf16 on GPU and float32 on CPU. Needs a `transformers` release with the model and the weights from Hugging Face (`HF_TOKEN` is read from the environment if the repo asks for it). Imported lazily, so the server starts without it |
| Gender model | `audeering/wav2vec2-large-robust-24-ft-age-gender` ([backend/gender.py](backend/gender.py)), loaded lazily from `models/wav2vec2-age-gender/` and reused (GPU if available). If `transformers` or the weights are missing, diarization still finishes and every speaker's gender is "unknown" (`gender_error` in `diarization.json`) |
| ASR | Hosted Bodhan API ([backend/asr.py](backend/asr.py)), `POST https://api.bodhan.ai/v1/audio/transcriptions`, model `indic-transcribe` |
| Translation | Hosted Bodhan API ([backend/translate.py](backend/translate.py)), `POST https://api.bodhan.ai/v1/chat/completions`, model `indic-translate` |
| TTS | Hosted Bodhan API ([backend/tts.py](backend/tts.py)), `POST https://api.bodhan.ai/v1/audio/speech`, model `indic-speak` |
| Translation check | OpenRouter, Gemma 4 31B ([backend/review.py](backend/review.py)); studio flow only |
| Keys | ASR, translation and TTS use **separate Bodhan keys**: `asr.api_key(service)` reads `BODHAN_ASR_KEY` / `BODHAN_TRANSLATE_KEY` / `BODHAN_TTS_KEY` if set, otherwise the `asr:<key>` / `translate:<key>` / `tts:<key>` line in `bodhan.txt` at the project root. The check uses `OPENROUTER_API_KEY`, else an `openrouter:<key>` line there |
| Lip-sync | Runs outside the app's venv, in the LatentSync venv (`/data1/pratyaymishra_data/latentsync`), through `lipsync/run.sh`; see [step 6](#6-lip-sync-post-v2runsidlipsync) |

## Steps

### 0. YouTube download (optional; `backend/youtube.py`, endpoints in `studio.py`)
A link is **checked** first (title, length, thumbnail, nothing downloaded) so the user can pick the part they want; only that part is downloaded. As soon as it's ready the UI creates the run from it (no preview, no second cut; `range_start` / `range_end` aren't sent). `GET /v2/youtube/{fetch_id}/video` is still there but the m3 UI no longer uses it.
- **`POST /v2/youtube/info`** (JSON `{url}`): reads the video's info with yt-dlp (no download) and returns `{url, title, duration, thumbnail, uploader, max_seconds}`. `url` is the canonical watch URL, `thumbnail` YouTube's image URL (the browser loads it directly), `max_seconds` the longest part allowed (3600). 400 for a bad link, a live stream, no length or a video yt-dlp can't read; 500 if yt-dlp isn't installed. Synchronous (a few seconds).
- **`POST /v2/youtube`** (JSON `{url, height, start, end}`, `height` 144–720, default 720; `start` / `end` in seconds, optional, a missing end meaning to the end of the video; 400 above 720, for a bad link, an end less than 0.5 s after the start, or a part over 60 min): returns a fetch record at once and downloads in a background thread.
  - **Part only:** when `start` / `end` select less than the whole video, yt-dlp's `download_ranges` hands the streams to ffmpeg, which seeks into them, so only that part is fetched; `force_keyframes_at_cuts` re-encodes it for an exact cut. A part needs a **dynamically linked ffmpeg** (`NET_FFMPEG_BIN`: env `YT_FFMPEG_BIN`, else `ffmpeg` on `PATH`, e.g. `/usr/bin/ffmpeg` from apt): the bundled static `FFMPEG_BIN` crashes (SIGSEGV, exit -11) when it opens a URL. Without one, a part fails with an error saying so; whole-video downloads still use `FFMPEG_BIN`. yt-dlp checks for ffmpeg before a part without reading `ffmpeg_location` (only its CLI's context variable, else `PATH`), so the download thread sets `FFmpegPostProcessor._ffmpeg_location` too. The file starts at 0 at `start`. A part whose end is past the video's end is clamped to it; one that's then shorter than 0.5 s is an error. A part that covers the whole video is downloaded normally.
  - **Link check:** only `youtube.com` / `m.youtube.com` / `music.youtube.com` / `youtu.be` links, with a `watch?v=`, `shorts/`, `embed/` or `v/` path. Only the 11-character video id is kept; the URL given to yt-dlp is rebuilt as `https://www.youtube.com/watch?v=<id>` (playlists are ignored), so the server never fetches an address the user typed.
  - **Checks before downloading** (error status otherwise): not a live stream, has a length, the part (or the whole video, without one) **at most 60 min** (`MAX_SECONDS`). Longer videos are fine as long as a shorter part is picked.
  - **Format:** `bv*[height<=H]+ba/b[height<=H]`, merged to mp4 with the app's ffmpeg (`FFMPEG_BIN`). `yt-dlp` is imported only when a fetch starts, so the server runs without it; a fetch then fails with "yt-dlp isn't installed".
- **`GET /v2/youtube/{fetch_id}`** (poll): `status` `checking` → `downloading` → `ready` or `error`, plus `title`, `duration` (the whole video's), `section` (`[start, end]` of the part, or `null` for the whole video), `percent` (video and audio counted together; for a part, ffmpeg only reports at the end, so it jumps from 0 to 100), `error`, `url`, `height` (the requested cap). 404 once consumed or discarded. The state is saved, so a finished download is still there after a server restart; one that was still downloading then comes back as `error` ("interrupted by a server restart").
- **`GET /v2/youtube/{fetch_id}/video`**: the file once `ready` (range requests work, so seeking does).
- **`DELETE /v2/youtube/{fetch_id}`**: discards it; one still downloading is stopped by its progress hook (a part only when ffmpeg finishes, since that's its only progress report; the file is then deleted).
- **On disk:** `storage/_youtube/<fetch_id>/video.mp4` and `fetch.json` (the record, written on every status change but not on progress ticks). A failed fetch keeps only `fetch.json`. Downloads nobody used are deleted after 24 h, whenever a new fetch starts.

### 1. Upload and diarize (`POST /v2/runs`)
- **Form fields:**
  - `file` (the video), **or** `fetch_id` of a `ready` YouTube download, exactly one of them. The download's file is moved into the run (saved as `input.mp4` / `original.mp4`), the run's name is the video's title, and `run.json` gets `source_url` and `source_section` (the downloaded part of the YouTube video, `[start, end]` in its seconds, or `null`); the run's own times start at 0 at that part's start;
  - `language`, the spoken language, required, a code from `/languages` → `asr`;
  - `range_start` / `range_end` (seconds), optional: the portion to process. A missing end means to the end of the video.
- **Errors:** 400 for an unknown language, an end that isn't after the start, neither or both of `file` and `fetch_id`, or a `fetch_id` that isn't ready. 500 if the ASR key is missing (checked now rather than after diarization).
- **Saving:** creates `storage/<run_id>/`. The upload is saved as `input<ext>`, or as `original<ext>` when a portion is given.
- **Returns at once** with status `uploaded`. In the background (`_diarize_step`), with the status at each stage:

| Status | What happens |
|---|---|
| `trimming` | only with a portion: `ffmpeg -ss … -t …`, re-encoded to `input.mp4` (exact cut). All times from here on are relative to the portion |
| `extracting_audio` | `audio.wav` (44.1 kHz stereo). `input_url` is added to the record from here on |
| `separating` | Mel-Band RoFormer → `vocals.wav`, `bg_noise.wav` |
| `diarizing` | Nemotron-3-Diarization on `vocals_16k.wav` → cleaned turns → each speaker's gender (wav2vec2 age/gender model on up to 30 s of their speech, see [Diarization](#diarization)) → `diarization.json`; then, same status, faces and Light-ASD on the video (`_faces_step`, see [Face-based fixes](#face-based-fixes-studio-flow)) → `faces.json`, and the fixes they suggest (split / merge / relabel) recorded in `diarization.json` and applied (`ASD_APPLY`, on). The run's `diarization` timing includes this |
| `chunking` | pauses → `pauses.json`; single-speaker segments of at most 20 s of audio including padding (`MAX_AUDIO`; 19.7 s of speech) → `chunks.json` (text `null`) |
| **`diarized`** | `run.json` written; the record now has `speakers` and `segments`. **Stops here** |

### 2. Transcribe, then translate (`POST /v2/runs/{id}/transcribe`)
- **Body:** `{"target_language": "hi"}`, or `null` / no body for transcription only. The code must be one of the 23 translation languages (`translate.LANGUAGES`).
- **Errors:** 404 for an unknown run, 400 for an unknown target, 500 if the translation key is missing (checked up front, unless the target equals the spoken language), 409 while a step is running.
- A run that's already transcribed (or translated) is returned as it is, with no requests, unless the body has **`"redo": true`**, which transcribes again:
  - Optional **`"language"`** (an ASR code) transcribes in another spoken language; it replaces the run's `language`. A `target_language` is optional too; without one the step ends after ASR and the run keeps the target it had.
  - Every segment gets `text: null` and loses its `error`, then goes through `_asr_step` as above. The run's stage doesn't go back: it stays at the furthest stage it reached (`_advance`), and the translation, dub and lip-sync are **kept but marked outdated** (see "Redoing a stage" below).
  - Errors as above, plus 403 for an earlier (legacy) job and 500 if the ASR key is missing.
- The record's `target_language` / `target_language_name` are set at once, so the UI can say that translation follows.
- Otherwise the status becomes `transcribing` and `_asr_step` runs in the background:
  1. Segments with an `error` from an earlier attempt get `text: null` and lose the error. Transcripts that already arrived are kept, because `chunks.json` is saved even when a fatal error stops ASR. So a retry only sends the failed and missing segments. `asr_done` starts at the number of segments kept.
  2. `asr.transcribe_chunks(..., progress=report)` cuts `chunks/<id>.wav` for those segments and sends one request at a time (see [ASR](#asr) for retries and fatal errors).
  3. **After every segment,** `report()` replaces the record's `segments` and `asr_done`. The next poll shows that text.
  4. At the end, `chunks.json` holds the transcripts. `run.json` gets `stage: "transcribed"`, `asr_failed`, the ASR timing and the `target_language`. Without a target, the status becomes `transcribed` and the step ends.
  5. **With a target,** the status becomes `translating` and `_translate_step` runs in the same thread (below).
- **Failures:**
  - A segment whose request fails gets `error` (shown as "Transcription failed").
  - A fatal error (bad key, no credit) sets status `error` with `failed_at: "transcribing"`. The stage stays `diarized`, so the UI offers "Retry transcription".

### 3. Translation (`_translate_step`; also `POST /v2/runs/{id}/translate`)
- **Redo:** a body with **`"redo": true`** (allowed from `transcribed` on) clears every translation, check result and `translation_original` and translates and checks again, to the given or the saved target. The stage stays where it was; the dub and lip-sync are kept, marked outdated.
The same batching as the legacy flow: `translate.translate_chunks` (see [Translation](#translation) for the request format, markers, bisecting and retries).
1. Every segment's `translation_error` is cleared. Its `translation` is cleared only if the target differs from the run's saved `target_language`. Otherwise translations that already arrived are kept, since `chunks.json` is saved even when a fatal error stops translation, so a retry only sends the failed and missing segments. `run.json` is saved with the new `target_language` before any request. The record gets `translate_done` = segments kept and `translate_total` = segments with non-empty text. Segments whose ASR failed or came back empty are skipped.
2. Consecutive segments are packed into batches of at most 30 segments and 700 characters, one request at a time. **After every batch,** `report()` replaces the record's `segments` and `translate_done`, so the next poll shows that batch's translations.
3. If the target equals the spoken language, the text is copied with no requests.
4. `chunks.json` holds `translation` per segment. `run.json` gets `translation_failed`, `translation_requests` and the translation timing.
5. The translation check does **not** run here; it is a stage of its own (3b), started by the user.
6. At the end, `run.json` gets `stage: "translated"`, and the status becomes `translated`.
- **Failures:**
  - A segment whose batch fails, even after splitting, gets `translation_error` (shown as "Translation failed").
  - A fatal error (bad key, unsupported language) sets status `error` with `failed_at: "translating"`. The transcripts are already saved and the stage stays `transcribed`, so the UI offers "Retry translation".
- A new target clears every segment's `review`, `review_error` and `translation_original` along with its translation.
- **`POST /v2/runs/{id}/translate`** runs this step alone on a `transcribed` run: to retry, or to translate a run transcribed without a target. Body `{"target_language": code}`; it defaults to the run's saved target. Errors: 404 unknown run, 403 earlier (legacy) job, 409 if not yet transcribed or a step is running, 400 / 500 as above. A translated run is returned as it is.

### 3b. Translation check (`_review_step`; `POST /v2/runs/{id}/review`)
A stage of its own, run only when the user asks. An LLM reads each segment's source and translation and rewrites the ones that have problems. Edits are applied at once; the translation from before the check is kept, so each edit can be undone. [backend/review.py](backend/review.py).
- **Model:** Gemma 4 31B (`MODEL` = `google/gemma-4-31b-it`) on OpenRouter (`https://openrouter.ai/api/v1/chat/completions`), temperature 0.2, `max_tokens` 8000, `response_format` json_schema (parsed from the text as well, for providers that ignore it).
- **Key:** env `OPENROUTER_API_KEY`, else an `openrouter:<key>` line in `bodhan.txt`. Without one the request fails with 500 (the run stays translated).
- **Not offered** when the target equals the spoken language (the "translation" is the transcript copied).
- **Skips segments the user edited** (`text_edited` or `translation_edited`, see [7. Editing a segment](#7-editing-a-segment)): they are never sent and don't count in `review_total` / `review_done`.
- **What it checks**, as issue tags per segment: `too_long`, `punctuation`, `broken_meaning` (a sentence cut across segments; it may move words between neighbouring segments of the **same speaker**, never across speakers), `mistranslation`, `too_literal` (word for word, so the intended meaning, idiom or tone is lost), `untranslated`, `wrong_gender` (the speaker's first-person gendered forms in the target, e.g. Hindi "ja rahi hoon" / "ja raha hoon", don't match the segment's `gender`; only self-references are fixed, never words about other people, nothing when the gender is `unknown` or the speaker is quoting someone). It keeps the existing script, register and code-mixing.
- **Length budget:** `max_chars = slot × 1.4 (TARGET_SPEED) × 14 chars/s (DEFAULT_CHARS_PER_SEC, per-language overrides in CHARS_PER_SEC)`, i.e. the longest translation that fits its slot at 1.4×, below the dub's 1.58× cap. The rate is an estimate; it can be tuned per language from dubbed runs (`tts_duration` vs translation length).
- **Windows:** the segments to check (those with a translation and no `review` yet, or a failed one) go **25 at a time** (`WINDOW`), one request after another. Each request also carries the **2 neighbouring segments on each side** (`CONTEXT`) as read-only context, so a sentence cut at a window edge is seen. Each segment is sent as `{id, speaker, gender, slot_s, source, translation, chars, max_chars, editable}`; `gender` is its speaker's (`gender.load`, read from `diarization.json` when the check starts, so a corrected gender is used), `"unknown"` when not known.
- **Reply:** `{"edits": [{id, issues, translation}]}`, only the segments it changes. The default prompt tells it not to explain its changes, and the schema has no `reason` field (a reason is still kept if a custom prompt's reply includes one in the text). Edits are dropped (and logged in `review_raw/dropped.json`) when the id isn't editable in that window, a segment is edited twice, no known issue is given, or the text is empty. A `too_long` rewrite that is longer than the original isn't applied; the segment keeps its translation, flagged, with a note.
- **Per segment:** `review = {issues, reason, model, changed, reviewed}` (`reason` is `null` with the default prompt) (`reviewed` = the edited text when `changed`; `issues` empty when it was fine), `translation_original` (the translation from before the check, set on the first edit), or `review_error`. **After every window,** `report()` replaces the record's `segments` and `review_done`.
- **Failures:** a reply that is cut off or isn't the JSON asked for splits the window in half and retries each half; a single segment that still fails gets `review_error`. Retries and `Retry-After` as for translation. A 401 / 402 / 403 stops the check: the remaining segments get `review_error`. A failed check never fails the step: `run.json` gets **`review`** = `{model, requests, flagged, changed, failed, error}` and the `review` timing, and the run is `translated` with its translations as they are.
- **System prompt:** `review.PROMPT` is the default. A run can have its own, saved in `run.json` as `review_prompt` (the record has the one in use as `review_prompt` and `review_prompt_custom`).
  - **`GET /v2/review-prompt`** returns the default (`{prompt, max_chars}`).
  - **`PUT /v2/runs/{id}/review-prompt`**, body `{"prompt": text}`: saves it for the run. An empty prompt, or the default text, goes back to the default. At most 20000 characters (400 otherwise); 403 earlier job, 409 while a step runs. It runs nothing.
  - `{source}` and `{target}` in it are replaced by the language names (plain text replacement, so other braces, such as a JSON example, are fine). Only the system prompt is editable: the segments (user message) and the JSON schema (`response_format`) are fixed. `info["review"]["custom_prompt"]` notes whether a check used a custom one.
- **`POST /v2/runs/{id}/review`** runs the check on a `translated` or `dubbed` run with the run's prompt, for the segments that failed or were never checked. Body `{"redo": true}` first undoes every edit (`review.reset_chunks`: puts back `translation_original`, clears `review` / `review_error`) and checks all segments again. Errors: 404 unknown run, 403 earlier job, 409 if not translated, if the translation is the transcript copied, or a step is running, 500 without an OpenRouter key. Status `reviewing`, then back to the run's stage. If the check changed any translation, the run's `stale` gets `dub` and `lipsync` (a dub made earlier is kept, outdated).
- **`POST /v2/runs/{id}/segments/{seg_id}/translation`**, body `{"use": "original" | "reviewed"}`: for a segment the check edited, puts back the translation from before the check, or the check's edit again. Changes `chunks.json` at once and returns the record. Errors: 400 bad `use`, 403 earlier job, 404 unknown run or segment, 409 while a step runs or if the check didn't edit the segment. A dubbed run keeps its dub; the next Dub redoes that segment's speech, since its text changed (`tts_text`).

- **`POST /v2/runs/{id}/speakers/{speaker}/gender`**, body `{"gender": "female" | "male" | "unknown"}`: corrects a speaker's detected gender. Saved in `diarization.json` (that speaker's entry gets `gender` and `manual: true`), so the suggested voices and the next dub follow it; a dubbed run keeps its dub until it is dubbed again. Returns the record with `speakers` (each with `gender`, `gender_confidence`, `gender_manual`) and, once a target is set, `voices` re-suggested (the changed speaker's earlier dub voice is dropped; `null` for "unknown"). Errors: 400 bad `gender`, 403 earlier job, 404 unknown run or speaker, 409 while a step runs.

### Redoing a stage
Transcription, translation, the dub and the lip-sync can each be run again from the UI (**Redo a stage** in the action area, and **Dub again** / **Lip-sync again**). Diarization can't be redone; start a new run from the same video.
- **Results after the redone stage are kept, not cleared.** `run.json` gets `stale`: a list of the stages whose input changed since they were made, from `translation`, `dub` and `lipsync` (only those that exist). The record has it as `stale`, and the UI shows an **outdated** pill on those rows.
- **What marks what:** redoing transcription marks `translation`, `dub`, `lipsync`; redoing translation marks `dub`, `lipsync`.
- **What clears it:** finishing the translation clears `translation`; a dub (or refit) clears `dub` and `lipsync` (the old lip-sync file is deleted then); a lip-sync clears `lipsync`.
- **Stage:** it never goes back. A dubbed run being re-transcribed stays `dubbed`; the status shows the running step.
- **Hand edits:** redoing transcription drops every segment's `text_edited`, `retranslate` and `refresh`; redoing translation (or a new target) drops `translation_edited`, `retranslate` and `refresh` along with the translations.

### 4. Dub (`POST /v2/runs/{id}/dub`)
- **Body:** `{"voices": {"1": "Kavya", "2": "Amit"}, "strategy": "merged", "style": "news"}`. `style` is one of the API's 14 speaking styles (`tts.STYLES`, also in `/tts-options` as `styles`): `news`, `AIR style news`, `TV style news`, `educational lecture`, `single person narration audiobook`, `children's stories`, `advertisements`, `Customer Care`, `happy`, `sad`, `anger`, `fear`, `surprise`, `disgust`. Null or missing = the neutral reading (no style sent). One style for the whole dub. Speakers left out get a voice automatically (`tts.assign_voices`: a distinct voice of the speaker's detected gender, the target language's voices first; speakers of unknown gender get the remaining voices). The strategy defaults to the run's last one, else `vanilla`.
- **Errors:** 404 unknown run, 403 earlier (legacy) job, 409 if not `translated` / `dubbed` or a step is running, 400 for an unknown voice, speaker, strategy or style, 500 if the TTS key is missing.
- **A dubbed run can be dubbed again** (e.g. other voices): TTS is redone only for segments whose voice, style or text changed, or whose clip failed or is missing; then the dub is redone. With the same voices and style, no TTS requests are sent and only the fit is redone. The stage stays `dubbed` meanwhile.
- **In the background (`_dub_step`):**
  0. Segments whose edited transcript hasn't been translated again yet (`retranslate`) are translated first (`_retranslate`, one request for all of them, no status change). After TTS, every segment's `refresh` mark is dropped (except one whose re-translation failed), since the whole dub is redone.
  1. **Status `synthesizing`:** `tts.synthesize_chunks(..., reuse=True)` keeps earlier clips that still exist and were made from the same text with the same voice and style (`tts_text`, `tts_style` per segment; a clip from before `tts_text` was stored counts as made from the current text, and changing a translation records the old text first, `review.set_translation`) and clears the other TTS results. It then reads each remaining segment's translation aloud, one request at a time, into `tts/<id>.wav`. `instructions` is `{"lang": <target>}`, plus `"style"` when one was picked. **After every segment,** `report()` replaces `segments` and `tts_done` / `tts_total`. Each segment then has `tts`, `tts_voice` and `tts_duration`, so the UI shows the speed-up it will need right away.
  2. **Status `dubbing`:** `_fit_step` → `dubbing.build_speed_dub(..., strategy)` (no API requests):
     - **Per clip:** `slot = end − start`, `tts_duration` = the **whole clip as returned** (no edge-silence trimming). **Loudness** is matched to the original speaker in the slot (95th-percentile frame RMS of `vocals_16k.wav` vs the clip, gain clamped to 0.25–4). **Vanilla speed** = `max(1, tts_duration / slot)`, no cap.
     - **Fitting units** come from the strategy (below). Each unit's audio is its clips with the **original gaps between them as silence**; it is sped up with ffmpeg `atempo` by `max(1, unit length / unit span)`, where the span runs from its first segment's start to its last one's end, **capped at 1.58×** (`MAX_SPEED`, every strategy). A unit that needs more runs past its span (into the next unit, which still starts at its own time). Never slowed down, never cut, no borrowing; only `banded` / `banded_fine` / `cadence` change pauses (`cadence` also shortens some and trims the clips' edge silence).
     - Each unit is written to `dub/<first id>.wav` and added to the track at its first segment's `start`.
     - `chunk["dub"] = {slot, tts_duration, vanilla_speed, speed, duration, gain, unit, unit_size}` (`speed` is the unit's, applied after the cap; `vanilla_speed` and `needed_speed` are uncapped; `unit` its first segment's id), or `dub_error`. `duration` is the segment's length in the dub, including the silence added inside its own pauses. `banded` / `banded_fine` / `cadence` add `needed_speed` (the unit's speed before the floor), `stretched` (all seconds added to the unit: restored gaps plus stretched pauses), `restored` (the gaps' part of it) and `end_gap` (seconds still short of the span). `cadence` also adds `trimmed` (the segment's TTS edge silence removed; its `tts_duration` and `vanilla_speed` are of the trimmed clip), `compressed` (seconds taken out of its unmatched pauses), `matched_pauses` (its pauses aligned to the speaker's) and `onset` (the unit's silence kept before its first word).
   - **Strategies** (`dubbing.STRATEGIES`, listed by `GET /v2/dub-strategies` as `[{key, description}]`):

     | Strategy | Units |
     |---|---|
     | `vanilla` | every segment on its own, so `speed` = its vanilla speed (at most 1.58×) |
     | `merged` | after vanilla, **chains of neighbours less than 0.8 s apart** (`MERGE_GAP`, end of one to start of the next) **of the same speaker** become one block **if any of them has a vanilla speed above 1.0×**. Chains where everything fits stay as single segments, exactly as in vanilla. A segment without a clip, or a speaker change, breaks a chain |
     | `banded` | the `merged` units, then a **speed floor**: every unit gets `max(its needed speed, fastest unit's needed speed − 0.2)` (`BAND`; the fastest counted as at most 1.58×, so the floor is at most 1.38×), then the 1.58× cap, so the pace stays even across the video. A unit that ends before its span (sped up beyond what it needs, or its speech is shorter than the span) is filled in two steps. **1.** The gaps between its segments, shrunk by the speed-up, get back their **original length** (silence added in each gap's middle; scaled down evenly if that would overshoot the span). **2.** Its **pauses of ≥ 0.5 s** (`STRETCH_PAUSE`) in that audio are stretched: a pause of length `x` grows by `k·x²`, with one `k` per unit solved (bisection) so the unit fills its span, each pause capped at **1.5 s** (`STRETCH_MAX`). If the capped pauses can't fill it, the rest stays as silence at the end. Pauses are 10 ms frames below the clip's 95th-percentile level − 35 dB (`PAUSE_DB`), not counting edge silence; the restored gaps inside a merged block count as pauses too. Silence is inserted in the middle of each pause |
     | `banded_fine` | `banded`, but pauses of **≥ 0.25 s** (`STRETCH_PAUSE_FINE`) are stretched, so single sentences without long pauses can fill their span too |
     | `cadence` | `banded`'s units, with a wider speed floor: the fastest unit's needed speed **− 0.35** (`CADENCE_BAND`; the fastest counted as at most 1.58×, so the floor is at most 1.23×), raised to at least **1.1×** (`CADENCE_MIN_FLOOR`) when the fastest is above 1.3× (`CADENCE_MIN_FLOOR_FROM`); then **neighbouring units** (adjacent in time, any speaker) are kept within **0.2×** of each other (`CADENCE_NEIGHBOUR_STEP`) by raising the slower one (a forward and a backward pass, never above the fastest). The TTS is placed by **where the original speaker paused** (`_cadence_plan`, `_cadence_fill`). See below |

     A merged block can use its members' spare time and the gaps between them, so an overrunning segment next to a short one needs less speed-up; every segment in the block gets the block's speed.

     **`cadence`, step by step.** `banded` finds pauses only in the TTS and stretches them by their own length, so a TTS pause from translated punctuation can grow while the speaker on screen is talking, and the speaker's real pauses are talked through. `cadence` looks at both sides:
     1. **Speech / silence per 10 ms frame** (`_voiced`), for each TTS clip and for the original vocals (`vocals_16k.wav`) over the unit's span: frames below the 95th-percentile level − 35 dB (`PAUSE_DB`) are silent; silences under 50 ms inside speech count as speech (`MIN_SPEECH_BRIDGE_S`, plosives), then speech under 40 ms counts as silence (`MIN_NOISE_SPIKE_S`).
     2. **Trim:** each TTS clip's leading and trailing silence is cut to 20 ms (`EDGE_PAD_S`) before anything else, so its length, vanilla speed, gain and units (as `merged`) and the floor (as `banded`) all use the trimmed clip.
     3. **Pauses and speech progress:** TTS pauses of ≥ 0.2 s (`TTS_PAUSE_CANDIDATE_S`; shorter silences are often stop closures inside words) and original pauses of ≥ 0.2 s (`ORIG_PAUSE_MIN_S`), not at the edges, plus one pause per boundary between the unit's segments on each side (the gap, widened over the silence around it; in the original, the gap counts as silence). Each pause gets `p`, the share of the unit's speech (silence excluded) before it. A TTS pause is **matched** if an original pause is within 0.12 in `p` (`PROGRESS_TOLERANCE`); a boundary matches the same boundary.
     4. **Compress:** if the unit is longer than its span, every unmatched TTS pause over 0.25 s (`UNMATCHED_TTS_PAUSE_THRESH_S`) shrinks to 0.15 s (`UNMATCHED_TTS_PAUSE_FLOOR_S`), silence taken from its middle. Then the unit's speed is set as in `banded` (needed speed, floor, 1.58× cap), with the cadence floor and neighbour step from the table above, and the whole unit is sped up in one `atempo` pass.
     5. **Onset:** up to `min(original silence before the first word, 0.4 s, the unit's spare time)` (`ONSET_MAX_S`) of silence goes before the dub, so it starts when the speaker does.
     6. **Anchors:** dynamic programming picks a monotonic sequence of (TTS pause, original pause) pairs maximising Σ original pause length × (1 − |Δp| / 0.12) − 0.5 × |stretch speed − unit speed| (`SPEED_PENALTY`). Between two anchors, the stretch's needed speed is TTS length / original window; its speed is that, at least 1× and the floor, at most 1.58×. A stretch is allowed only if its needed speed is at most max(1.58×, the unit's) and its speed is within **0.85–1.20×** of the unit's (`LOCAL_SPEED_MIN_RATIO`, `LOCAL_SPEED_MAX_RATIO`). With no allowed anchors the unit is one stretch. Every stretch plays at the unit's speed; each anchor's pause grows (never shrinks) so the speech after it starts where the original's does, but only up to **`max(x, y) + 0.3 s`** and never beyond 1.5 s (`_matched_cap`: `x` the TTS pause, `y` the original's, `MATCHED_PAUSE_SLACK_S`, `STRETCH_MAX`), so a short TTS pause isn't blown up to absorb drift; the speech after a capped anchor starts early.
     7. **Leftover time** (a unit still ending before its span) goes only to pauses **after the last anchor**, so the alignment holds: boundary gaps back toward the original's, matched pauses toward their original's length (both at most 1.5 s), then the rest by `k · w` (bisection): `w = max(x, y)²` up to `max(x, y) + 0.3 s` (at most 1.5 s) for matched pauses (`x` its length, `y` the original's), `0.05 · x²` up to 0.3 s for unmatched ones (`UNMATCHED_STRETCH_WEIGHT`, `UNMATCHED_STRETCH_MAX_S`). Silence goes in the middle of each pause. Whatever is still missing stays as silence at the end (`end_gap`).
  3. **Mix:** the 24 kHz track → 44.1 kHz stereo, plus `bg_noise.wav` and, outside every segment, the original `vocals.wav` (laughter and reactions; `GAP_GAIN`, `GAP_GUARD`, `GAP_FADE`, see [Mix and mux](#mix-and-mux)), scaled down if it would clip → `dubbed_vocals.wav`, `dubbed_audio.wav`, and `dubbed.mp4` (video copied, dub as track 1 and the default, original audio as track 2).
  4. `run.json` gets `stage: "dubbed"`, `voices`, `tts_style`, `tts_failed`, `dub` (`strategy`, `speed_floor` (banded / banded_fine / cadence only), `fitted`, `failed`, `units`, `merged`, `sped_up`, `min_speed`, `median_speed`, `max_speed`; cadence adds `matched_pauses`, the run's total) and the `tts` / `dub` timings. Status `dubbed`.
- **Failures:** a segment whose TTS fails gets `tts_error` ("Speech failed"). A fatal TTS error (bad key, no credit) sets status `error` with `failed_at: "synthesizing"`; the stage is unchanged, so the UI offers "Retry dub". The clips made so far are saved in `chunks.json`, so Retry dub with the same voices and style only requests the rest.

### 5. Refit (`POST /v2/runs/{id}/refit`)
- **Body:** `{"strategy": "merged"}`. Redoes only stage 2–4 of the dub (`_fit_step`) from the stored `tts/<id>.wav` clips, with **no API requests**: status `dubbing`, then `dubbed` with the new `dub` summary and per-segment `dub`. `dub/` is cleared first, since units change with the strategy.
- **Errors:** 404 unknown run, 403 earlier job, 409 if not `dubbed` or a step is running, 400 for an unknown strategy. A failure sets status `error` with `failed_at: "dubbing"`; the previous dub files may be partly overwritten.

### 6. Lip-sync (`POST /v2/runs/{id}/lipsync`)
- **No body.** For a `dubbed` run with `dubbed.mp4`. Details and test results: [lipsync_plan.md](lipsync_plan.md).
- **Runs outside the app's venv:** each step is `lipsync/run.sh <step> <run dir>`, a subprocess with the LatentSync venv in a systemd scope with **MemoryMax 12 GB** (`LIPSYNC_MEM_MAX`), on the first GPU with **no other compute processes and ≥ 8 GB free**. If there is none, the step fails with "no free GPU".
- **One lip-sync at a time across the app** (`_lipsync_slot`); a run waiting for it has status `lipsync_queued`.
- **In the background (`_lipsync_step`):** clears any earlier lip-sync (`lipsync/`, `lipsynced.mp4`), then:
  1. **Status `lipsync_analysing`:** `lipsync/prepass.py` finds shots, tracks faces (detection on every 2nd frame), scores who is speaking with Light-ASD on the original vocals (or reuses all of that from the run's `faces.json`, made at diarization), matches speakers to faces with the diarization, and writes the **speaking ranges** (≤ 30 s each) to `lipsync/plan.json`.
  2. **Status `lipsyncing`:** `lipsync/worker.py`:
     - **Crops:** for each range, a fixed head crop scaled so the face is about 220 px, and that speaker's dubbed voice alone.
     - **Lip-sync:** LatentSync 1.5 (10 steps, guidance 1.5, DeepCache).
     - **Check:** each synced clip is scored with SyncNet against the same crop unsynced. It's **kept** only if it scores ≥ 3.0 and ≥ 1.5 more; otherwise it's **rejected** and that part keeps the original video. A range where LatentSync finds no face is **skipped**.
     - **Paste-back:** the kept clips are pasted into `dubbed.mp4`'s video at their boxes (feathered edges, 4-frame fades) → `lipsynced.mp4`, with `dubbed.mp4`'s audio tracks copied.
     - **Progress:** `lipsync/progress.json`, written about once a second: `status` (`cropping`, `loading`, `lipsyncing`, `checking`, `compositing`, `done`), `range` / `ranges`, `seconds_done` / `seconds_total` (seconds of video; the current range counts in 16-frame batches) and `eta_s`. The server copies it into the record's **`lipsync_progress`** every 2 s.
  3. `run.json` gets **`lipsync`**: `people`, `speaker_person`, `ranges`, `kept` / `rejected` / `skipped` (range ids), `range_seconds`, `kept_seconds`, `times` (per stage), `peak_ram_mb`, `peak_vram_mb`; plus the `lipsync` timing. Status back to `dubbed`.
- **A new dub or Refit deletes the lip-sync** (`_clear_lipsync` in `_fit_step`), since it no longer matches the audio. A segment refresh instead updates only that segment's part (`--update`, see [7. Editing a segment](#7-editing-a-segment)).
- **Errors:** 404 unknown run, 403 earlier job, 409 if not dubbed or a step is running. A failed step sets status `error` with `failed_at` = the lip-sync status it was in, and the message names the step's log (`lipsync/prepass.log`, `lipsync/worker.log`). Going over the RAM cap kills the step and says so. The dub is untouched.
- **Cost on the test runs (1 GPU):** about 7.4× the video's length when a face is on screen the whole time: pre-pass 0.35×, LatentSync 5.6–5.8 s per synced second, check 0.9×, paste-back 0.1×. Peak RAM ≈ 4–5.5 GB, VRAM ≈ 9.6 GB.

### 7. Editing a segment
The user can rewrite a segment's transcript or translation and then redo **that segment alone**. Nothing else in the run is redone, and nothing else is marked outdated.
- **`PUT /v2/runs/{id}/segments/{seg_id}/text`**, body `{"text": …}` (from `transcribed` on): saves the transcript and sets `text_edited`. If the segment has a translation, or the run is translated, it also gets **`retranslate`** and **`refresh`**: its old translation stays shown until it is translated again.
- **`PUT /v2/runs/{id}/segments/{seg_id}/translation`**, body `{"text": …}` (from `translated` on): sets the translation (`review.set_translation`, so the old speech is known to be from other text) and `translation_edited`, and drops `review`, `review_error`, `translation_original`, `translation_error` and a pending `retranslate`. In a dubbed run the segment gets **`refresh`** (otherwise there's nothing after the translation to redo).
- Both: the text is trimmed; 400 when empty or over 5000 characters, 403 earlier job, 404 unknown run or segment, 409 before that stage or while a step runs. They run nothing; they return the record. Text equal to the current one changes nothing.
- **`POST /v2/runs/{id}/segments/{seg_id}/refresh`** (no body): for a segment marked `refresh`. Errors: 403 earlier job, 404 unknown run or segment, 409 if it isn't marked or a step runs, 500 if a needed key (translation, TTS) is missing. Status **`refreshing`**; the record's **`refresh`** = `{segment, step}` gives the part running (`translating`, `synthesizing`, `dubbing`, `lipsync_queued`, `lipsync_analysing`, `lipsyncing`). In the background (`_refresh_step`):
  1. **Translation** (only with `retranslate`): `_retranslate` translates that segment alone (`translate_chunks(..., only={id})`). If it fails, the old translation is put back, the marks stay, `translation_error` is set and the step fails.
  2. Not dubbed yet: done. In a dubbed run:
  3. **Speech:** `synthesize_chunks(..., reuse=True, only={id})` with the run's voices and style: one request (none if its text didn't change). The step fails if it has no clip.
  4. **Fit, vanilla, alone** (`dubbing.refit_segments`): the run's strategy, floor, neighbour step, trimming and pause changes are **not** used. The segment's clip is matched in loudness, sped up just enough to fit its slot (at most 1.58×) and placed at its start. If it was part of a merged block, the block is taken apart and **each of its segments is fitted alone the same way** (no requests; a unit's `dub/<id>.wav` holds the whole block, so it can't be cut). Their `dub` gets `refit: "vanilla"` (`unit` = own id, `unit_size` 1). The track is rebuilt from every unit's `dub/<id>.wav` at its first segment's start and mixed again (`dubbed_vocals.wav`, `dubbed_audio.wav`, `dubbed.mp4`). The run's `dub` summary keeps its strategy and floor; its counts are redone, plus `refit_vanilla` (segments fitted alone after edits). `run.json` gets `refreshes` + 1 (the UI's cache key for the dub and lip-sync files).
  5. **Lip-sync** (only if the run has one): with the lip-sync slot, the pre-pass runs again (it reuses `faces.json`, so it's quick), then `lipsync/run.sh worker <run> --update <t0>,<t1> --speakers <n>`. `t0..t1` covers where the refitted segments' dub played before and plays now, plus their slots. The worker syncs only the new plan's ranges of those speakers that overlap that span, widened until no old clip of theirs is cut in two. It keeps every other clip from the last run's `clips.json`; the kept ones are renamed `clips/keep<time>_<id>.mp4`, with a `file` field, since the new plan's range ids start at 0 again, and `clips.json` is rewritten at once so a failed update can be run again. The paste-back onto the new `dubbed.mp4` uses the old and the new clips. `lipsync` in `run.json` is redone from the new plan and clips; its `times` are those of the update. `refreshes` + 1.
  6. The segment's `refresh` is dropped; `timings.refresh` is set; status back to the run's stage.
- **Failures** set status `error` with `failed_at: "refreshing"` and leave the segment marked, so its button retries. A failure in the lip-sync leaves the new dub and the old `lipsynced.mp4`.
- **Later full steps:** **Dub again** translates any pending `retranslate` segments first and redoes everything with the picked strategy (the vanilla refits are gone). **Refit** refits everything and keeps the `refresh` marks. **Lip-sync again** redoes the whole video.

### Delete a run (`DELETE /v2/runs/{id}`)
- **Removes** the run's whole folder in `storage/` (upload, stems, segments, transcripts) and its in-memory record. Returns `{run_id, deleted: true}`.
- **While deleting**, the run's status is `deleting`, which counts as a running status, so no step can start on it.
- **Errors:** 404 for an unknown run, 403 for an earlier (legacy) job, 409 while a step is running, and 500 if the folder can't be removed (the run is then `error`).

## Stage details (shared by both flows)

The studio steps above and the [legacy flow](#legacy-flow-legacyhtml) call the same functions for these stages.

### Trim
Only with a portion (`_trim`): `ffmpeg -ss <start> -i original.* -t <end − start>`, keeping the first video and audio stream, **re-encoded** (libx264 `veryfast`, CRF 18, yuv420p; AAC 192k; `+faststart`), so the cut is exact rather than snapped to a keyframe. Output `input.mp4`; every later timestamp and `dubbed.mp4` refer to this cut, starting at 0.

### Audio extraction
`ffmpeg -y -i input.* -ac 2 -ar 44100 audio.wav` (`extract_audio`). A failing ffmpeg run raises an error.

### Source separation
`separate()` runs batched Mel-Band RoFormer (`_demix`, see [Setup](#setup-at-startup)) on `audio.wav` to extract the vocals. `vocals.wav` is the vocals stem; `bg_noise.wav` is `audio − vocals`. Both 44.1 kHz stereo PCM16. The separation timing includes the model load on the first request.

### Diarization
`diarize_vocals` in [backend/diarization.py](backend/diarization.py):
1. **Downsample:** `vocals.wav` → `vocals_16k.wav` (mono, 16 kHz, pcm_s16le), reused for ASR, gender, loudness matching, `cadence` and lip-sync.
2. **Nemotron-3-Diarization** (offline mode: the model cuts the file into its own streaming chunks), no speaker count given. A frame counts as a speaker's when its probability is above `THRESHOLD` (0.5); speaker channels (up to 8, ordered by first arrival) become `(speaker, start, end)` segments, which overlap where people talk over each other.
3. **Flatten** to one label per moment: sorted by start, a partial overlap is cut at its midpoint; a segment fully inside the previous one is dropped.
4. **Drop silent turns (`_drop_silent`):** a segment with fewer than **20 %** (`MIN_VOICED`) of its 20 ms frames above the [pause detection](#pauses-and-asr-chunking) silence threshold is dropped. The model works on level-normalised features, so faint stem bleed in a stretch without speech can otherwise be marked as a turn.
5. **Clean:** drop segments shorter than **0.3 s** (`MIN_SEG`); drop a segment shorter than **0.5 s** (`INTERJECTION`) when both neighbours belong to the same other speaker (a pause in that speaker's turn).
6. **Relabel** speakers `1..n` in order of first appearance.
7. **Gender per speaker (`gender.classify_speakers`),** in the same status: per speaker, their **longest turns first** (turns under 1 s skipped), at most **30 s** in all (`MAX_SECONDS`), in windows of at most **10 s**. The wav2vec2 model gives female / male / child; child is ignored, female vs male renormalised and averaged weighted by length. `female` / `male` when the winning side reaches **0.65** (`MIN_CONF`) and there are at least **3 s** of usable speech (`MIN_SPEECH`), else `unknown` (the user picks the voice). If the model can't load or run, `genders` is `{}` with `gender_error`; the run carries on.
8. **`diarization.json`** (`dropped_silent`: segments removed in step 4; `seconds`: speech the classifier heard; `manual: true` on a gender the user corrected):
   ```json
   {"num_speakers": 2, "dropped_silent": 1, "turns": [{"speaker": 1, "start": 0.52, "end": 7.9}, ...],
    "genders": {"1": {"gender": "female", "confidence": 0.93, "seconds": 30.0}, "2": {"gender": "unknown", "confidence": 0.58, "seconds": 12.4}}}
   ```

### Face-based fixes (studio flow)
`_faces_step` in [backend/studio.py](backend/studio.py), right after `diarize_vocals`, still status `diarizing`. Audio decides **when** someone speaks; faces only decide **who**, and only where they are clear.
1. **`lipsync/run.sh faces <run dir> <video>`** ([lipsync/faces.py](lipsync/faces.py)), in the LatentSync venv with the lip-sync's RAM cap and free-GPU rule. It holds the lip-sync slot (`_lipsync_slot`), so it waits while a lip-sync runs (the status stays `diarizing`). Log: `faces.log`.
2. **Analysis** (`prepass.analyse`, the pre-pass's own code): shot cuts, SCRFD faces on every 2nd frame, IoU tracks, people (ArcFace), Light-ASD scores of each track against `vocals_16k.wav`. See [step 6](#6-lip-sync-post-v2runsidlipsync).
3. **Pieces:** each audio-only turn split at shot cuts (`prepass.assign`). A piece has a **clearly speaking face** (`speaking_face`) when it is ≥ **1 s** (`FIX_MIN_S`), its best eligible face (not static, ≥ 40 px) scores > 0, leads the next eligible face, or 0 if it is alone, by ≥ **1.0** (`FIX_MARGIN`), and ≥ **60 %** (`FIX_POSITIVE`) of that face's frames in the piece score above 0.
4. **Speaker × person table** (`fix_speakers`): the seconds of clear pieces per (audio speaker, person). A pair with ≥ **2.5 s** (`VOTE_MIN_S`) makes that person one of the speaker's people, taken most seconds first; a person is skipped if they aren't surely different from one already taken (never on screen at the same time as them and mean ArcFace similarity ≥ **0.25**, `DISTINCT_SIM`).
5. **Final speakers:** one per person in the table, plus each audio speaker with no person (off-screen voice, narrator) as is. This one rule covers:
   - **split:** an audio speaker with two or more people becomes one speaker per person;
   - **merge:** audio speakers sharing a person become one;
   - **relabel:** a clear piece whose person is in the table goes to that person, whoever's turn it was.
6. **Pieces with no clear face** stay with their audio speaker (its one person, if it has one). If that speaker was split, the piece goes to the person of that speaker's **clear piece just before it**; the clear piece after it wins only if it is ≥ **5×** closer (`AFTER_WEIGHT`), since the camera usually cuts to someone as they start speaking. A piece under 0.3 s (`MIN_SEG`) takes the speaker of the piece before it in its turn (or after it, if first).
7. Touching same-speaker pieces are joined and speakers renumbered `1..n` in order of first appearance.
8. **`faces.json`** at the run root: `fps`, `frames`, `people`, `shots`, `tracks` (per-frame `boxes` and `scores`), `fixes` (`{"type": "split", "speaker", "into", "people", "seconds"}`, `{"type": "merge", "speakers", "into", "person", "seconds"}` or `{"type": "relabel", "turn", "start", "end", "from", "to", "person", "track", "score", "lead", "positive"}`; `speaker`, `speakers` and `from` as in the audio-only turns, `into` and `to` as in the new ones), `turns` (with the fixes), `speaker_map` (audio-only speaker → list of new speakers), `stats`. Kept by a new dub or Refit; the lip-sync pre-pass reuses it.
9. **`apply_faces`** writes `asd` to `diarization.json`: `{applied, error, fixes, speaker_map}`. With **`ASD_APPLY = True`** (the default) and at least one fix, `turns` become `faces.json`'s, the audio-only ones are kept as `turns_raw`, `num_speakers` and the genders are redone on the new turns, and chunking uses them. With `False` (a dry run) the fixes are only recorded.
10. **If the step fails** (no free GPU, RAM cap, a model error) `faces.json` is removed, `asd.error` has the message and the audio-only turns are used; the run carries on.

### Pauses and ASR chunking
`make_chunks`: the cleaned turns become chunks of at most 20 s of audio, padding included, kept as long as possible because every chunk is one rate-limited ASR request. History and reasoning: [chunking_strategy.md](chunking_strategy.md).

| Constant | Value | Meaning |
|---|---|---|
| `LONG_PAUSE` | 4.0 s | A same-speaker gap at least this long ends a run. Shorter gaps stay inside the run (the silence is sent, and billed, as audio) |
| `MAX_AUDIO` | 20 s | Longest audio in one ASR request, padding included. The API docs say 30 s, but that isn't reliable |
| `MAX_CHUNK` | 19.7 s | `MAX_AUDIO − 2 × PAD`: longer runs are split, and no chunk's speech span exceeds it |
| `MIN_PAUSE` | 0.5 s | Silent stretches at least this long are pauses |
| `SILENCE_DB` | −30 dB | Frames this far below the **whole file's** 95th-percentile level are silent |
| `PAD` | 0.15 s | Padding each side for the ASR cut |
| `SUSTAIN` | 0.2 s | Averaging window for the no-pause fallback |
| `FALLBACK_WINDOW` | 6 s | Where speech runs past `MAX_CHUNK` without a pause, the fallback cut is searched in the last this-many seconds |

The energy envelope is the 20 ms-frame RMS of `vocals_16k.wav`, smoothed over 100 ms.
1. **Pauses (`find_pauses`)** over the whole file: stretches of silent frames of at least `MIN_PAUSE`, including gaps between speakers and leading / trailing silence → `pauses.json` (`{silence_db, min_pause, count, total_seconds, pauses: [{start, end, duration}]}`).
2. **Runs:** consecutive same-speaker turns joined into one span; a speaker change or a gap of at least `LONG_PAUSE` starts a new run.
3. **Short runs** (span ≤ `MAX_CHUNK`) become one chunk.
4. **Global split (`_split` / `_cut_options`)** for longer runs: every pause inside the run is a cut option weighted by its length (the pause belongs to neither chunk). Wherever speech runs past `MAX_CHUNK` without a pause, a fallback cut at the lowest `SUSTAIN`-averaged energy in the last `FALLBACK_WINDOW` is added (weight 0). A shortest path picks the split with the **fewest chunks**, then the **most pause time** at its cuts (e.g. a 47 s run gives three chunks of 13–16 s, not 5 + 5 + 15 + 12 s).
5. **Padding:** `cut_start` / `cut_end` = `start − PAD` / `end + PAD`, limited to the midpoint of the gap to the neighbouring chunk (any speaker) and clamped to the audio.

`chunks.json`: `[{"id": 3, "speaker": 2, "start": 41.2, "end": 58.9, "cut_start": 41.05, "cut_end": 59.05, "text": null}]`. `start` / `end` are the speech span (display and timing); `cut_start` / `cut_end` what's cut for ASR. The studio flow calls these chunks **segments**.

### ASR
`asr.transcribe_chunks`:
1. **Only chunks still to do** (`text` null or an `error`); the rest are kept, so a retry only sends what's missing.
2. **Cut:** each chunk's `[cut_start, cut_end]` of `vocals_16k.wav` → `chunks/<id>.wav` (16 kHz mono PCM16, zero-padded id), kept for debugging.
3. **Request:** `POST /v1/audio/transcriptions` with `model=indic-transcribe`, `language=<spoken language>`, a bearer key; **one at a time** (`WORKERS = 1`; 4 in parallel got 21 of 37 chunks 429'd), 60 s timeout.
4. **Errors:** 429, 5xx and network errors are retried up to 5 times (`RETRIES`), waiting 5, 10, 20, 40, 60 s (`BACKOFF` doubled, capped at `MAX_WAIT`), or the server's `Retry-After` if longer, up to 300 s (`RETRY_AFTER_MAX`). 401 / 402 / 403 fail the **whole step**. Anything else fails only that chunk (`text: null`, `error`). The dashboard logs successes as `openai/indic-transcribe` and gateway throttles as `indic-transcribe`; same model.
5. **Progress** after every chunk; `chunks.json` is rewritten (UTF-8, native script) even when a fatal error stops the step.

Spoken languages (25): as, bn, bhb, bho, brx, doi, en, gu, hi, kn, ks, kok, mai, ml, mni, mr, ne, or, pa, sa, sat, sd, ta, te, ur. Billed per second of audio sent. Very short chunks (under about 1 s) may come back empty or as junk.

### Translation
`translate.translate_chunks`, over the chat-completions route:
```json
{"model": "indic-translate", "messages": [{"role": "user", "content": "<text>"}],
 "target_language_code": "hi", "target_script": "codemix", "source_language_code": "en"}
```
- **Script:** `codemix` (`TARGET_SCRIPT`): native script with common English words kept in English. Left out for an English target (the API rejects it there).
- **Response:** `choices[0].message.content`; truncated if `truncated: true` or `finish_reason` is `length`.
- **Why not `/translate`:** the docs recommend it, but the live gateway returned 404 on every request (2026-10-20); the console quickstart uses this route.
- **`source_language_code`:** sent whenever the spoken language is a translation code (so not for `bhb`, `bho`). Generation settings (`temperature`, `max_tokens`) are rejected by the API, so none are sent.

1. **Skips:** chunks without text; chunks that already have a `translation` (their `translation_error` is cleared first; clearing translations for another target is the caller's job); if the target equals the spoken language, the text is copied with no requests.
2. **Batching:** consecutive chunks, at most 30 (`MAX_BATCH_CHUNKS`) and 700 characters (`MAX_BATCH_CHARS`; lowered from 4000, where the model left a third of the output in English) per request. A longer chunk goes alone. Far below the 32K-token context, and a 10-minute video is usually a handful of requests.
3. **Markers:** each chunk is one line `[i] <text>`, blank lines between; a single-chunk batch has no marker. `_parse` splits the output on the markers: every `1..n` exactly once, no text before the first; unmarked lines join the previous chunk.
4. **Bisecting:** markers that don't map back, `truncated: true`, or a 413 split the batch in half and retry each half, down to single chunks; a single chunk that still fails gets `translation_error`.
5. **Throttle and retries:** the model allows about 16 requests per 60 s, so `_throttle()` sends at most 15 (`RATE_LIMIT`) per 61 s (`RATE_WINDOW`), shared by all jobs, retries included. 429 / 5xx / network errors are retried as for ASR. 401 or `unsupported_language` fail the whole step; any other 4xx, or retries running out, fail only that batch's chunks (no bisecting). The latest `X-Ratelimit-Api_key-Limit-Requests` / `…-Max_parallel_requests` headers are returned as `translation_rate_limits`.
6. **Progress** after every top-level batch; `chunks.json` is rewritten even when a fatal error stops the step.
7. **Raw log:** every attempt (retries, failures, split batches) → `translation_raw/<attempt>.json`, numbered from `0001`: `attempt`, `time` (UTC), `url`, `request` (the exact body; the key is in a header and isn't stored), `status`, `headers`, `body` (with `usage`), or `error` for network failures.

Target languages (23): as, bn, brx, doi, en, gu, hi, kn, ks, kok, mai, ml, mni, mr, ne, or, pa, sa, sat, sd, ta, te, ur (`bhb` and `bho` can be transcribed but not targeted). Only output tokens are billed. Each batch is translated independently, with no context across batch boundaries; a batch can mix speakers.

### TTS
`tts.synthesize_chunks`: `POST /v1/audio/speech` with `{"model": "indic-speak", "input": "<translation>", "voice": "Kavya", "instructions": "{\"lang\": \"hi\"}"}` (plus `"style"` in `instructions` when one is given). Returns WAV, PCM16, 24 kHz mono.
- **Voices (`assign_voices`):** one per speaker for the whole video. Speakers with a chosen voice keep it (two may share one on purpose). A speaker of known gender (from `diarization.json`) gets a distinct unused voice of that gender, the target language's first, then other languages'; reused only once all of that gender are taken. The rest (unknown gender, or runs from before gender detection) get the remaining voices: the target language's first, alternating female and male (Hindi: Kavya → Amit → Suhani), then every other voice in table order. An English target uses the Hindi pool (`FALLBACK_LANG`). Any voice can read any language.
- **Suggested voices (`suggest_voices`):** the same assignment, except a speaker of `unknown` gender with no chosen voice gets `null` (the user picks); if they don't, synthesis still assigns one.
- **Re-dubbing:** before the first request, each chunk's `tts_error`, `tts_voice`, `tts_style`, `tts_text`, `tts_duration` are cleared and `tts_file` set to null, except, with `reuse=True` (studio flow only), chunks whose clip still exists and was made from the same text, voice and style.
- **One request per chunk, one at a time;** chunks without a translation are skipped. Retries as for ASR. 401 / 402 / 403 fail the whole step (`FatalTTSError`; `chunks.json` is still written); any other error, or a 200 whose body isn't WAV, fails only that chunk (`tts_error`).
- **Output:** `tts/<id>.wav`; each chunk gains `tts_file`, `tts_voice`, `tts_style` (null = neutral), `tts_text`, `tts_duration`.
- **Styles** (`STYLES`, 14): see [step 4](#4-dub-post-v2runsiddub). The legacy flow never sends one.

Voices (female / male): as Prastuti/Ankur, bn Ishita/Sourav, brx Gwrbw/Sansuma, doi Preeti/Sham, gu Dhara/Parth, hi Kavya, Suhani/Amit, kn Deepika/Adarsh, kok Anjali/Sandeep, ks Zoon/Ishfaq, mai Vaidehi/Madhukar, ml Lakshmi/Kiran, mni Thoibi/Chaoba, mr Anagha/Chinmay, ne Srijana/Sagar, or Itishree/Akash, pa Kaur/Manpreet, sa Bharati/Aryaman, sat Phulmani/Sibu, sd Moomal/Rano, ta Anitha/Arun, te Sravani/Vamsi, ur Saba/Zaid. Every translation target is also a TTS language.

### Mix and mux
`_mix_and_mux` in [backend/dubbing.py](backend/dubbing.py), used by both `build_speed_dub` (studio) and `build_dub` (legacy):
- **Track:** the fitted clips on a silent 24 kHz (`DUB_SR`) track the length of the video, resampled by ffmpeg to **44.1 kHz** and duplicated to **stereo** → `dubbed_vocals.wav`.
- **Mix:** + `bg_noise.wav`, + the original `vocals.wav` at `GAP_GAIN` (1.0; 0 = off) **outside every segment**, so laughter, cheers and reactions in the vocals stem aren't lost. The mask (`_gap_mask`) is 0 inside each chunk's `cut_start`..`cut_end` widened by `GAP_GUARD` (0.05 s) and 1 elsewhere, faded over `GAP_FADE` (0.05 s). The span counts even where a dub clip ends early, so the original speech never plays in the silence it leaves. If the mix would clip, it's scaled down as a whole → `dubbed_audio.wav`.
- **Video (`dubbed.mp4`):** the input's video stream copied unchanged, plus two AAC tracks: track 0 **Translated** (the default, so single-track players play the dub) and track 1 **Original** (the input's audio, left out if there is none).

## Shared endpoints

| Endpoint | Behaviour |
|---|---|
| `GET /languages` | `{"asr": [{"code", "name"}, ...], "translation": [...]}`: spoken languages and translation targets, for the UI's dropdowns |
| `GET /tts-options` | `{"voices": {"hi": {"female": [...], "male": [...]}, ...}, "fallback_lang": "hi", "styles": [...]}` |
| `GET /download/{id}/{stem}` | `input` (the video worked on), `vocals`, `bg_noise`, `dubbed_audio`, `dubbed_vocals` (`audio/wav`), `dubbed_video`, `lipsynced_video` (`video/mp4`), `diarization`, `chunks`, `pauses` (JSON). 400 for anything else, 404 for a missing file. Studio run ids work here too |
| `GET /download/{id}/tts/{chunk_id}` | One chunk's `tts/<id>.wav`, or 404 |
| `/` | Static mount of `ui/`: `index.html` (studio), `m3.html`, `legacy.html` |

## The run record (`GET /v2/runs/{id}`)

From memory while the server knows the run, otherwise loaded from disk (`_load`). Records are replaced, never changed in place, and `version` goes up on every change.

```json
{
  "run_id": "…32 hex…", "version": 57,
  "status": "synthesizing",              // a running status, "diarized", "transcribed", "translated", "dubbed" or "error"
  "stage": "translated",                 // furthest step reached: null (not yet diarized), "diarized", "transcribed", "translated", "dubbed"
  "stale": [],                           // finished stages made from an earlier input, after a redo: "translation", "dub", "lipsync"
  "name": "interview.mp4", "created": "2026-10-21T14:03:11",
  "language": "hi", "language_name": "Hindi", "range": [12.0, 95.5],
  "legacy": false, "num_speakers": 2,
  "timings": {"separation": 41.2, "diarization": 18.3, "asr": 70.4, "translation": 12.1, "review": 9.4},
  "asr_failed": 0, "asr_done": 23, "asr_total": 23,
  "target_language": "en", "target_language_name": "English",   // null without translation
  "translation_failed": 0, "translate_done": 22, "translate_total": 22,
  "review": {"model": "google/gemma-4-31b-it", "requests": 1, "flagged": 5, "changed": 4, "failed": 0, "error": null},
  "review_done": 22, "review_total": 22,
  "voices": {"1": "Kavya", "2": null},  // the last dub's voices, others suggested by gender (null = gender unknown, the user picks); {} without a target
  "tts_style": "news",                   // null = neutral
  "tts_failed": 0, "tts_done": 9, "tts_total": 22,
  "dub": {"strategy": "merged", "fitted": 22, "failed": 0, "units": 19, "merged": 3, "sped_up": 7,
          "min_speed": 1.0, "median_speed": 1.0, "max_speed": 1.31},   // + "refit_vanilla" after a segment refresh
  "refreshes": 0,                        // segment refreshes done (they rewrite the dub / lip-sync files in place)
  "refresh": {"segment": 4, "step": "synthesizing"},   // while status is "refreshing"
  "dubbed_audio_url": "/download/<run_id>/dubbed_audio",   // null until dubbed
  "dubbed_video_url": "/download/<run_id>/dubbed_video",
  "input_url": "/download/<run_id>/input",
  "speakers": [{"speaker": 1, "segments": 14, "seconds": 61.3, "gender": "female", "gender_confidence": 0.93}, …],  // gender: "female" | "male" | "unknown" (null before gender detection)
  "segments": [{"id": 0, "speaker": 1, "start": 0.52, "end": 7.9, "text": "…" | null, "error": null,
                "translation": "…" | null, "translation_error": null,
                "translation_original": "…" | null,   // before the check, only for segments it edited
                "review": {"issues": ["too_long"], "reason": "…", "model": "…", "changed": true, "reviewed": "…"} | null,
                "review_error": null,
                "tts": true, "tts_voice": "Kavya", "tts_duration": 6.2, "tts_error": null,
                "dub": {"slot": 5.0, "tts_duration": 6.2, "vanilla_speed": 1.24, "speed": 1.08, "duration": 5.74,
                        "gain": 0.8, "unit": 3, "unit_size": 2} | null,   // + "refit": "vanilla" when fitted alone after an edit
                "dub_error": null,
                "text_edited": false, "translation_edited": false,   // rewritten by the user
                "retranslate": false,                                // edited transcript, not translated again yet
                "refresh": false}, …],                               // its translation / dub / lip-sync are behind its text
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
 "translation_failed": 0, "translation_requests": 1,
 "review": {"model": "google/gemma-4-31b-it", "requests": 1, "flagged": 5, "changed": 4, "failed": 0, "error": null}}
```

## UI ([ui/index.html](ui/index.html))

Single self-contained page, no external libraries. The look follows Apple's design language: SF-style system font, a soft pastel gradient mesh behind translucent, blurred panels (top bar, sidebar, cards), large rounded corners, pill buttons and a blue-to-violet gradient accent. It is **light by default**; the ☀/☾ button in the top bar switches to a dark variant and remembers the choice (`localStorage`). The previous design is kept as `ui/index.backup.html`.

**Material 3 Expressive variant:** `ui/m3.html`, served at `/m3.html`. Same markup, script and endpoints as `index.html` (it is a copy with its own stylesheet), so a change to the page's behaviour has to be made in both. It loads Google Sans (regular, medium, semibold, bold; used for all text, no width or optical axes) and Material Symbols Rounded from Google Fonts (system fonts if offline; icons then show as their names). Design: M3 tonal colour roles for light and dark, with neutral black-and-white surfaces (only the primary, secondary and tertiary roles take the scheme's hue), in six **colour schemes** picked from the palette button in the top bar (Violet, the default; Lagoon; Forest; Citrus; Sunset; Rose; each sets `data-scheme` on `<html>` and is remembered in `localStorage`, applied before first paint; a saved scheme that no longer exists falls back to Violet), the expressive shape set (scalloped "cookie" / "sunny" shapes on the logo, drop zone and background), pill buttons that square off while pressed, spring motion, a morphing loading indicator, a wavy progress bar, an extended FAB for **New video**, past-run names that wrap and clip at two lines, a sidebar with no visible scrollbar and a sticky "Past runs" heading, and a run view where the page scrolls the segments panel as a whole (the action area, the segments and the texts below it) while the top bar and the left column (video, speaker timeline) stay in place; on narrow screens the left column scrolls with the page. Respects `prefers-reduced-motion`.

- **Top bar:** brand, a step tracker **Upload → Diarize → Transcribe → Translate → Dub**, a **Debug** button, the theme button, and **+ New video**. Debug is **off by default** (remembered in `localStorage`, set as `data-debug` on `<html>`); off hides the explainer hints (`.hint`, except the prep status and the prompt dialog's message), the segment check line (`.seg-review`), **Edit prompt**, the "checked by …" part of the Translated row, the dub summary's speed stats (failures stay) and the per-segment fitting details (`.dbg`: block size, needed speed, pauses, trims, TTS → slot). The voice and speed badge stay. There is no link to the legacy UI any more; `ui/legacy.html` is still served at `/legacy.html`.
- **Step tracker:** the translation check, now a stage of its own, still counts as part of Translate while it runs.
- **Step tracker states:** done ✓, running (spinner), waiting for you (filled accent), failed (!).
- **Past runs sidebar:**
  - every run with its name, date, language, segment count, portion and a status pill (Processing / Diarized / Transcribing / Transcribed / Translating / Checking translation / Translated / Generating speech / Mixing dub / Dubbed / Failed);
  - click to open; the open run is highlighted;
  - refreshed when a run changes stage, every 4 s while any run is processing, or with ↻;
  - on narrow screens it slides in from ☰.
- **Redo a stage:** a collapsed **Redo a stage** group at the bottom of the action area (not for earlier jobs). **Redo transcription** (with a language picker, after a confirmation) and, once translated, **Redo translation** (with a target picker). The dub and lip-sync already have **Dub again** and **Lip-sync again**. Results after a redone stage show an **outdated** pill until they are run again.
- **Upload view:**
  - a drag-and-drop zone, and next to it **Or paste a YouTube link** (only in `ui/m3.html`; `ui/index.html` still downloads the whole video in one step and has no part picker): a URL box and **Check link** (or Enter). The check shows the thumbnail, title, length and channel, then **From** / **To** boxes (`m:ss`, `h:mm:ss` or seconds; preset to the whole video, or its first 60 min), a two-handle slider over the video's length (1 s steps, synced both ways with the boxes; dragging keeps the part between 1 s and 60 min long, pushing the other handle; the part's length shows under it), **Whole video**, a **spoken language** list (required, same codes as the upload's), a resolution list (720p, 480p, 360p, 240p, 144p) and **Download & start**. The note under the box says how much will be downloaded, what's wrong with the times, or to pick the language (the button is disabled then). Editing the link hides the check. While it downloads: the title and a progress bar, or for a part "Downloading and cutting a to b…" without a bar; errors (bad link, too long, live, unavailable) show under the box. Once it's ready, `POST /v2/runs` with `fetch_id` and `language` starts the run and the run view opens; if that fails, the download is discarded and the error shows under the box. Dropping a file meanwhile stops waiting and discards the download.
  - once a file is chosen: the video preview and a settings card (uploads only; a YouTube download skips this).
  - **Spoken language** (required), and **Portion to process**: "From" / "To" in seconds, each with "Set to playhead", a bar showing the selection (click it to seek), and "Whole video". The end must be at least 0.5 s after the start.
  - **Upload & diarize** shows upload progress (XHR), then opens the run.
- **Run view, header:** name, language / portion / date, the status pill, **⤓ Dubbed MP4** (or **⤓ Lip-synced MP4**) and **Delete**.
  - **⤓ Dubbed MP4** appears once the run is dubbed and downloads `dubbed_video_url` (with `?v=<dub timing>-<refreshes>` so a re-dub or a segment refresh isn't served from cache; the dubbed audio and lip-synced video use the same key) as `<run name>_<target language>.mp4`. It plays the dub by default; the original audio is the second track. Once lip-synced it becomes **⤓ Lip-synced MP4**: `lipsync_video_url` (`?v=<lipsync timing>`) as `<run name>_<target language>_lipsynced.mp4`. It's disabled while a step runs, since a re-dub rewrites the file.
  - Delete asks for confirmation, then removes the run and returns to the upload view. It's hidden for earlier jobs and disabled while a step runs.
- **Run view, left:**
  - The left column stays in place while the right side (action area and segments) scrolls with the page, and the top bar stays pinned. Narrow screens scroll everything together.
  - **Video.** Without a portion it plays from the local file at once; with one, from the server's cut once it exists. Once lip-synced, `lipsynced.mp4` plays in Dubbed mode and the original video in Original mode; switching swaps the player's source and keeps the position, speed and play state.
  - **Audio switch** (once dubbed): **Original / Dubbed**. In Dubbed mode the video is muted and `dubbed_audio.wav` plays in a hidden `<audio>` kept in sync (play, pause, seek, rate, volume; re-synced when more than 0.25 s off). With the lip-synced video the same holds: Dubbed mode shows `lipsynced.mp4` muted with `dubbed_audio.wav` in the hidden `<audio>` (so a re-dub is heard before lip-sync is redone), Original mode shows the original video with its own sound.
  - **Speaker timeline:** one lane per speaker with the segments placed in time, a moving playhead (hidden at 0:00), click a lane to seek, and the segment under the playhead outlined. Each lane's label is `Speaker 1` followed by a **gender selector** (female / male / unknown), between the label and the lane. It is preset from the detection (the tooltip gives its confidence, or "set by you"). Changing it calls `POST /speakers/{n}/gender`; it's disabled while a step runs, and absent for earlier jobs. "unknown" means that speaker's voice has to be picked at the dub step.
  - **Legend:** per speaker, segment count and total speech time.
- **Run view, right:**
  - **Before diarization:** a processing checklist (upload, cut, extract, separate, diarize, segments) with the current stage spinning, and the error if it failed.
  - **From `diarized` on:** the **Speaker segments** list: colour bar, speaker, time range and length per segment. Clicking a row plays from its start, and the row under the playhead is highlighted and scrolled into view.
  - **Action box:**
    - `diarized`: the speaker and segment counts, a **Then translate to** picker ("No translation" or one of the 23 languages; defaults to English, or Hindi for English speech) and **Transcribe & translate · <language> → <target>** (just **Transcribe** with no target).
    - `transcribing`: a progress bar with `done / total`, noting that translation follows.
    - `translating`: ✓ Transcribed with its counts, then a second bar **Translating → <target>** with `done / total`.
    - `reviewing`: ✓ Transcribed and ✓ Translated, then a bar **Checking translation** with `done / total`.
    - `translated`: ✓ Transcribed and ✓ Translated, each with count, time and failures (Translated adds "checked by <model>: n edited, m flagged" and its failures in Debug mode only, or "check failed"). For a translated run (target ≠ spoken language) a **Translation check** block: state ("Not checked yet" / "n of m checked"), **Edit prompt** (opens a dialog with the run's system prompt in a text area, **Load default**, **Cancel**, **Save**; a custom prompt shows "· custom" on the button) and **Check translation** / **Retry check** / **Re-run check** (`POST /review`; re-running asks first, since it undoes the check's edits). Then a **voice picker** (one dropdown per speaker, every voice grouped by its recording language, the target language first, marked F / M; preset to the suggested voices, which follow each speaker's detected gender. A speaker whose gender is unknown shows "(gender unknown)" and "Choose a voice…", and **Dub** stays disabled until every speaker has a voice), a **Speaking style** picker (Neutral or one of the 14 styles; preset to the last dub's), a **Fitting** picker (`vanilla` / `merged` / `banded` / `banded_fine` / `cadence`, with the strategy's description below it) and **Dub · <target>**.
    - `synthesizing`: a bar **Generating speech** with `done / total`. `dubbing`: "Fitting and mixing the dub" with a spinner.
    - `dubbed`: ✓ Dubbed · <strategy> (· <style>) with how many segments were sped up, min–max and median speed, merged blocks, failures, and links to `dubbed.mp4` and `dubbed_audio.wav`. The **Fitting** picker with **Refit** (enabled when another strategy is picked; no API requests), and the voice and style pickers with **Dub again** (TTS redone for segments whose voice or style changed, with the picked strategy). A new style always needs Dub again, since it changes the TTS audio. A **Lip-sync** button (Lip-sync again / Retry lip-sync). Once lip-synced: ✓ Lip-synced with parts kept, synced seconds, parts left as the original, time, and links to `lipsynced.mp4` (open / download).
    - `lipsync_queued` / `lipsync_analysing` / `lipsyncing`: the dub rows, then "Waiting for the GPU" or "Finding who is speaking" (spinner), then a **progress bar** of seconds of video done, labelled with the stage and part ("Lip-syncing part 2 of 6", "Checking…", "Putting the video together") and the time left. The run's pill shows Waiting for GPU / Lip-syncing, then Lip-synced.
    - After a failed dub: the error plus **Retry dub**.
    - `transcribed` (no target, or a failed translation): ✓ Transcribed plus a **Translate to** picker and **Translate** / **Retry translation** with the error. Not for earlier jobs.
    - After a failed transcription: the error plus **Retry transcription**.
  - **Segment text:** "Not transcribed yet" before ASR, a shimmering placeholder while waiting, the transcript the moment it arrives (briefly highlighted), "(no speech recognised)" for empty text, or "Transcription failed" with the error as a tooltip.
  - **Segment translation:** a second line under the transcript (accent colour, left rule). A shimmering placeholder while its batch is pending, the translation the moment its batch arrives (briefly highlighted), or "Translation failed" with the error as a tooltip. Hidden for segments with no text and before translation.
  - **Segment check line** (Debug mode only; under the translation, only for segments with issues or a failed check): a tag **Edited** / **Original kept** / **Flagged** (an unapplied too-long rewrite), the issue tags (too long, punctuation, broken sentence, mistranslation, too literal, untranslated), **Revert** / **Use edit** (switches with `POST /segments/{id}/translation`; on a dubbed run a toast says to dub again), the reason, and the other version (the original struck through, or the unused edit). "Check failed" with the error as a tooltip.
  - **Segment dub line:** "Generating speech…" while pending; then ▶ (plays that segment's TTS clip, before speed-up; ⏸ while it plays, press to pause, ▶ again resumes; another clip or the video playing resets it), the voice, a **speed badge** (`1.00×` green, up to `1.30×` amber, above red) and "TTS 6.2 s → slot 5.0 s". The badge appears as soon as the clip arrives (computed from its length) and is replaced by the applied speed after the mix. In a merged block the line adds "block of N" and, when it differs, "(alone 1.24×)": the speed the segment would need on its own. With `banded` / `banded_fine` / `cadence`, also "(needs 1.10×)" when the floor raised it, "pauses +0.62 s" and "ends 0.30 s early" when the stretch couldn't fill the slot; the summary shows the floor. With `cadence`, also "2 pause(s) aligned", "pauses −0.45 s" (unmatched pauses shortened, over 0.05 s) and "trimmed 0.24 s" (edge silence, over 0.05 s). "Speech failed" / "Dub failed" with the error as a tooltip.
  - **Editing** (`ui/m3.html` only; not for earlier jobs; hidden while a step runs): a pencil after the transcript (once the run is transcribed) and after the translation (once translated) swaps the line for a text area with **Cancel** / **Save** (Esc / Ctrl+Enter). Save calls `PUT /segments/{id}/text` or `/translation`.
  - **Segment edit line** (under the dub line, always shown, unlike the check line): tags **Transcript edited** / **Translation edited**, and while the segment is marked `refresh`, **Not translated again yet** or **Dub is out of date** plus its own button: **Translate again** (not dubbed), **Translate & dub again** or **Dub again** (`POST /segments/{id}/refresh`; the tooltip lists what it redoes, including the lip-sync when the run has one). While it runs the button shows "Updating…" and the action box shows "Updating the edited segment (time, speaker)" with the current part (Translating / Generating speech / Fitting and mixing the dub, or the lip-sync progress). A failure shows "Updating the edited segment failed: …" without turning the dub button into Retry dub. The sidebar pill reads "Updating a segment". Edited segments don't count in the check's "n of m checked". In Debug mode a refitted segment's dub line adds "fitted alone after an edit", and the dub summary "n fitted alone after edits".
  - **Live updates:** rows are updated in place, so scroll position and highlighting are kept.
- **URL:** `#run=<id>` keeps the open run across reloads.
- **Errors:** non-JSON replies are shown with their HTTP status. Request errors appear as a toast.

## On-disk layout per run

```
storage/<run_id>/
├── original.<ext>     # the upload as sent (or the YouTube download), only with a portion
├── input.<ext>        # the video the run works on (input.mp4 when trimmed)
├── run.json           # name, language, portion, stage, target, voices, dub summary, timings (written at "diarized", updated after each step)
├── audio.wav, vocals.wav, bg_noise.wav, vocals_16k.wav
├── diarization.json, pauses.json
├── chunks.json        # segments; text filled in by ASR, translation by translation
├── translation_raw/   # every translation request and raw response (no API key)
├── review_raw/        # every translation-check request and raw response (no API key); dropped.json: edits not applied, and why
├── tts/0000.wav …     # TTS clip per segment, as returned
├── dub/0000.wav …     # the clip after speed-up and gain, as placed in the dub
├── dubbed_vocals.wav, dubbed_audio.wav   # dub track alone / mixed with bg_noise (44.1 kHz stereo)
├── dubbed.mp4         # video with the dubbed (default) and the original audio track
├── lipsync/           # plan.json, clips/ (crops, per-range audio, synced clips; keep<time>_<id>.mp4 = clips kept through a segment refresh), clips.json, progress.json, logs, work dirs
├── lipsynced.mp4      # dubbed.mp4 with the kept lip-synced parts pasted in
└── chunks/0000.wav …  # per-segment audio sent to ASR
```

## Legacy flow (`/legacy.html`)

The original full pipeline, with its endpoints unchanged in [backend/main.py](backend/main.py) and its UI in [ui/legacy.html](ui/legacy.html). It uses the same [stage details](#stage-details-shared-by-both-flows), but its own job records, checkpoints and dub fitting (`build_dub`, one global speed). Its jobs show up in the studio's past runs as read-only "Earlier job"s.

```
POST /upload ─► trim ─► extract ─► separate ─► diarize ─► chunk ─► ASR ─► "transcribed" (checkpoint)
POST /translate/{id} ─► translation ─► "translated"
POST /continue/{id} (voices) ─► TTS ─► build_dub (global speed, pause compress / borrow / stretch) ─► mix ─► "done"
POST /debug/refit/{id} ─► build_dub again with edited FitParams, into <job>/debug/
```

### Steps
| Step | Endpoint | Stages | Status while running | Ends with |
|---|---|---|---|---|
| 1. Transcribe | `POST /upload` | trim, extract, separate, diarize, chunk, ASR (`process_source`) | `uploaded`, `trimming`, `extracting_audio`, `separating`, `diarizing`, `chunking`, `transcribing` | `transcribed` (checkpoint saved) |
| 2. Translate | `POST /translate/{job_id}` | translation (`process_translate`) | `translating` | `translated` |
| 3. Speech & dub | `POST /continue/{job_id}` | TTS, `build_dub` (`process_dub`) | `synthesizing`, `dubbing` | `done` |

- **`POST /upload`:** multipart `file`, **required** `language` (ASR code) and `target_language` (translation code), optional `range_start` / `range_end`. 400 for an unsupported language or an end not after the start; 500 if any of the three Bodhan keys is missing. Saves `input<ext>` (or `original<ext>` with a portion) under `storage/<uuid4 hex>/` and returns at once `{status: "uploaded", job_id, language, target_language, range}`.
- **`POST /translate/{job_id}`:** 404 without a checkpoint, 409 while a step runs; an already translated job is returned as is. On success `meta.json` gets `translated: true` and `translation` (`failed`, `requests`, `rate_limits`, `seconds`).
- **`POST /continue/{job_id}`:** body `{"voices": {"<speaker>": "<voice>"}}` (others automatic). 404 / 400 unknown voice / 409. Translates first if not yet translated, then TTS (always redoes every chunk, no style) and `build_dub`. Can be called again with other voices.
- **Progress:** `GET /status/{job_id}` returns the in-memory record (404 if unknown; load it with `/checkpoint` after a restart). While a step runs it carries `chunks` and `asr_done` / `asr_total`, `translate_done` / `translate_total` (per batch), `tts_done` / `tts_total`. `stage` is the last finished step (`transcribed`, `translated`, `done`) and survives an `error`.
- **Checkpoint:** `meta.json` (languages, `video`, `range`, `translated`, step timings and counts) + `chunks.json`. `GET /checkpoints` lists up to 30 (`[{job_id, modified, language, target_language, range, stage, chunks}]`); `GET /checkpoint/{job_id}` rebuilds the record (`_record`): status `done` when translated and `dubbed_audio.wav` exists. The record has `speakers` (chunks, seconds, the longest chunk as `sample_start` / `sample_end` / `sample_text`, `gender`, `gender_confidence`), `suggested_voices`, the timings (`elapsed_seconds` = separation, `diarization_seconds`, `asr_seconds`, `translation_seconds`, `tts_seconds`, `dub_seconds`), failure counts, `tts_voices`, `dub`, and the `*_url` download links.

### Dub fitting (`dubbing.build_dub`)
From files on disk only (`tts/`, `chunks.json`, `vocals_16k.wav`, `bg_noise.wav`), no API requests. Settings in `FitParams`:

| Param | Default | Meaning |
|---|---|---|
| `silence_db` | −35 dB | TTS frames this far below the clip's 95th-percentile level are silent |
| `min_gap` | 0.1 s | Silent stretches at least this long are pauses, including gaps between words |
| `compress_factor` / `compress_max_cut` | 4× / 0.3 s | A pause can shrink to 1/4 of its length, losing at most 0.3 s |
| `borrow_max` | 1.0 s | A unit may run at most this far into the silence after / before its slot |
| `speed_quantile` | 0.95 | The global speed is this quantile of the speeds units need (1.0 = the highest) |
| `max_speed` | 2.0× | Cap on the global and per-unit speed; beyond it the clip is cut |
| `stretch_power` / `stretch_max_pause` | 2 / 1.5 s | Early units: each pause grows by `k · p^power`, at most to 1.5 s |
| `segment_speed` | false | Debug toggle: a speed per unit instead of one global speed (`seg_max_speed` 1.5×, `seg_step` 0.1×, `seg_spread` 0.3×) |
| `merge_gap` | 1.0 s | Consecutive chunks of the same speaker closer than this are fitted as one unit; 0 = off |

Preset `baseline (2026-10-20)` (`PRESETS`): `speed_quantile` 1.0, `min_gap` 0.05, `merge_gap` 0.
1. **Analyse each clip (`_analyse`):** 10 ms RMS smoothed over 30 ms; edge silence always trimmed; internal silences ≥ `min_gap` are resizable pauses; `compressible` = Σ `min(compress_max_cut, p · (1 − 1/compress_factor))`.
2. **Loudness** per chunk, matched to the original speaker in its slot (95th-percentile frame RMS), clamped to 0.25–4× (`GAIN_RANGE`).
3. **Units (`_units`, `_merge`):** same speaker, both with a clip, gap < `merge_gap`; the original gap (at least `min_gap`) becomes an ordinary pause.
4. **Borrowable silence (`_borrowable`):** up to `borrow_max` each side; a gap between units is split in half; the first / last unit owns the leading / trailing gap.
5. **Global speed:** `needed = (length − compressible) / (slot + borrowable)`; `S` = the `speed_quantile` of these, clamped to `[1, max_speed]`; every unit is sped up by `S`. With `segment_speed` (`_segment_speeds`): each unit targets `max(needed, min(length / slot, 1))` up to `seg_max_speed`, then speeds are only raised: to at least `fastest − seg_spread`, and within `seg_step` of neighbours; no extra per-unit speed-up, overflow is cut.
6. **Render (`_render`):** too long → compress pauses, borrow after then before, speed this unit beyond `S` (up to `max_speed`) only if `S` was capped, then cut with a 30 ms fade. Too short → stretch pauses by `k · p²` (bisection for `k`), then pad. Then `atempo` (pitch kept; chained in 0.5–2.0 stages), padded or trimmed to the window, placed at `start − borrowed_before`, saved to `dub/<first id>.wav`. Then [mix and mux](#mix-and-mux).
7. **Per chunk `dub`** (unit values repeated on each chunk; `gain` per chunk): `{tts_seconds, edge_silence_trimmed, slot_seconds, pause_count, pauses_before, pauses_after, stretch_k, borrowed_before, borrowed_after, speed, end_pad, cut, needed_speed, unit, unit_chunks, unit_start, gain}`, or `dub_error`. The job's `dub`: `speed_mode`, `global_speed`, `fitted`, `failed`, `units`, `merged`, `min_speed_used`, `max_speed_used`, `borrowed`, `padded` (> 0.05 s), `cut`, `params`.

### Debug refit endpoints
| Endpoint | Behaviour |
|---|---|
| `GET /debug/jobs` | Up to 20 finished runs with TTS clips, newest first: `[{job_id, modified, chunks}]` |
| `GET /debug/job/{job_id}` | `chunks` (with the fit), `FitParams` `defaults`, `presets`, `last_params`, `input_url`, `dubbed_audio_url`, `debug_audio_url` |
| `POST /debug/refit/{job_id}` | Body `{"params": {...partial FitParams}, "write_video": false}`. Re-runs `build_dub` into `<job>/debug/` (`dub/`, `dubbed_audio.wav`, `dubbed_vocals.wav`, optional `dubbed.mp4`, `params.json`, `fit.json`); the run's own files are untouched. Returns `stats`, `seconds`, `chunks`, cache-busted URLs |
| `GET /debug/file/{job_id}/{name}` | `dubbed_audio.wav`, `dubbed_vocals.wav`, `dubbed.mp4`, `fit.json` or `params.json` from `<job>/debug/` |

### Legacy UI
Video on the left (local file, or the server's copy when trimmed or loaded), **Original** and **Translated** subtitle columns with a "Now speaking" box each, rows synced to playback and clickable to seek. Video and target language dropdowns, an optional portion, **Upload & Transcribe**, a checkpoint dropdown with **Load**. After step 1, a voices panel: per speaker a colour swatch, counts, the longest chunk's text with **▶ Hear**, and a voice dropdown pre-filled with `suggested_voices`; then **Translate** and **Generate speech & dub** (later "Re-dub with these voices"). An **Original / Translated** audio switch (the video muted and `dubbed_audio.wav` played in a synced hidden `<audio>`), download links, and a **Debug** panel: run selector, one input per `FitParams` field, presets, **Refit**, a per-chunk fit table, and "also rebuild dubbed.mp4".

### On disk (legacy job)
As a studio run, but with `meta.json` instead of `run.json`, no `review_raw/`, `lipsync/` or `lipsynced.mp4`, and `debug/` after a refit (see above).

## Limitations
- **Polling, not push:** the UI polls about every 0.8 s, so a transcript shows up within a second of its request returning.
- **One request at a time:** ASR sends one request at a time (the API rate-limits), so segments arrive one by one, a few seconds apart. Translation starts only once ASR has finished, and arrives batch by batch (a batch holds only a few segments, so even a short video takes several).
- **The check's length budget is an estimate:** a fixed 14 characters per second for every language until `CHARS_PER_SEC` is tuned, so it can over- or under-trim some languages.
- **Speed-ups only:** clips are only sped up (per segment, or per merged block). Speeds are capped at 1.58× (`MAX_SPEED`), so a long translation in a short slot runs past its slot into the next one; a short one leaves silence after it (`banded` / `banded_fine` fill some of it by stretching pauses). TTS edge silence counts toward the clip length.
- **TTS one request at a time,** so a long video takes a while; the per-segment progress shows it.
- **One target per run:** re-translating into another language isn't offered; `POST /translate` only acts on a `transcribed` run.
- **No restart recovery:** a server restart during a step loses that step. Partial ASR and translation results aren't saved until each part finishes.
- **Speakers aren't named:** they're numbered 1..n in order of first appearance.
- **Re-encoded portions:** a picked portion is re-encoded (libx264 CRF 18), so `dubbed.mp4` isn't a bit-exact copy of the original stream; inputs with codecs MP4 can't hold may fail at the mux.
- **Nothing cleans up `storage/`** (except unused YouTube downloads after 24 h), and nothing stops a step once started.
- **Diarization model download:** without network, `HF_TOKEN` or accepted terms, diarization fails after separation has already run.
- **One silence threshold for the whole file:** a much quieter speaker, or audible stem bleed, can hide real pauses. `SILENCE_DB` hasn't been tuned.
- **Batched translation relies on the `[i]` markers;** if the model merges or reorders across them, the batch is bisected (worst case about one request per segment). No context crosses batch boundaries.
- **Gender detection can be wrong;** a speaker of unknown gender left unpicked (or an old run) may get a voice of the other gender.
- **TTS pitch varies between requests:** the same voice can come back up to about 4 semitones apart from segment to segment (run `be35…`, Amit: 138.7–172.7 Hz medians). `atempo` keeps pitch; nothing corrects it.
- **Speech outside segments isn't dubbed:** turns dropped as too short or as interjections, and segments whose ASR, translation or TTS failed, have only background (plus the original vocals mixed back outside segments). Laughter inside a segment's span is lost.
- **`bg_noise.wav` is an estimate** (`audio − vocals`), so faint traces of the original voice can remain under the dub.
- **Cost:** ASR sends the vocals to Bodhan, billed per second of audio; translation bills output tokens; TTS is one request per segment (roughly 40–80 for a 10-minute video).

## Planned (not implemented)
[ideas.md](ideas.md) describes the next stages: translation units that let one output sentence span several segments, context (summary, glossary, previous unit) passed between units, and finer timing than one slot per segment.
