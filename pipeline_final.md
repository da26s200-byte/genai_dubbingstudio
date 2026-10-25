# Pipeline (final flow)

Living description of the **studio flow**: the `/v2` API ([backend/studio.py](backend/studio.py)) and the UI at `/` ([ui/index.html](ui/index.html)). Update this file whenever that flow changes.

The older full pipeline (translation, TTS, dubbing, debug refit) still runs unchanged. Its UI is at `/legacy.html`, and it's documented in [pipeline.md](pipeline.md). This flow reuses that pipeline's components, so stage details (separation, diarization rules, chunking thresholds, ASR retries) are described there.

_Last updated: 2026-10-21 (first version: upload → diarize, then ASR on request with live segments; past runs; deleting runs; batched translation after ASR; dub step: TTS with picked voices, speed-up only; fitting strategies vanilla / merged / banded and Refit; TTS speaking style. 2026-10-22: lip-sync step; merging only within a speaker; banded floor 0.2, gaps restored before pauses are stretched, `banded_fine`; per-segment `duration` includes stretched pauses; speed capped at 1.58×; retries keep finished segments and only resend failed or missing ones, `Retry-After` honoured up to 300 s. 2026-10-23: translation check by Gemma 4 31B on OpenRouter after translation (`review.py`), with per-segment revert; TTS reuse also requires the same text (`tts_text`); speed cap lowered to 1.58×; the header download and the player switch to `lipsynced.mp4` once lip-synced; 2026-10-24: YouTube links downloaded first (≤ 720p, ≤ 60 min) and previewed before the run is created, translation batches of ≤ 700 chars; 2026-10-25: redo transcription / translation with outdated markers; the translation check is its own stage with an editable system prompt; fitting strategy `cadence`: TTS edge silence trimmed, pauses aligned to the original speaker's, speed floor 0.3 below the fastest unit)_

## Overview

```
upload, or a YouTube link downloaded first (≤ 720p, ≤ 60 min)  (+ spoken language, optional portion)
   │  background
   ▼
(trim) ─► audio.wav ─► Demucs (vocals / bg_noise) ─► Nemotron diarization ─► chunking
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
| Portion cut (`_trim`), audio extraction (`extract_audio`), Demucs separation (`separate`) | [backend/main.py](backend/main.py), passed in through `studio.configure(...)` |
| Diarization + cleanup (`diarize_vocals`), pauses and chunking (`make_chunks`) | [backend/diarization.py](backend/diarization.py) |
| ASR (`transcribe_chunks`, with its per-chunk `progress` callback), the language list, keys | [backend/asr.py](backend/asr.py) |
| Batched translation (`translate_chunks`, with its per-batch `progress` callback), the target language list | [backend/translate.py](backend/translate.py), unchanged |
| Translation check (`review_chunks`, per-window `progress`; `set_translation`) | [backend/review.py](backend/review.py), studio flow only |
| TTS (`synthesize_chunks`, per-segment `progress`), voices (`VOICES`, `assign_voices`, `suggest_voices`, `/tts-options`) | [backend/tts.py](backend/tts.py) |
| Speaker gender (`classify_speakers`, wav2vec2 age/gender model) | [backend/gender.py](backend/gender.py) |
| Speed-up-only dub (`build_speed_dub`, fitting strategies `STRATEGIES`), mix and two-track mux (`_mix_and_mux`, shared with the legacy `build_dub`) | [backend/dubbing.py](backend/dubbing.py) |
| Downloads (`/download/{id}/input`, `vocals`, `chunks`, …) | the existing endpoints in main.py; run ids are job ids |

## Steps

### 0. YouTube download (optional; `backend/youtube.py`, endpoints in `studio.py`)
A link is downloaded **first**, so the UI can play it and the user can pick the portion on the real player. Creating the run then takes the finished download.
- **`POST /v2/youtube`** (JSON `{url, height}`, `height` 144–720, default 720; 400 above 720 or for a bad link): returns a fetch record at once and downloads in a background thread.
  - **Link check:** only `youtube.com` / `m.youtube.com` / `music.youtube.com` / `youtu.be` links, with a `watch?v=`, `shorts/`, `embed/` or `v/` path. Only the 11-character video id is kept; the URL given to yt-dlp is rebuilt as `https://www.youtube.com/watch?v=<id>` (playlists are ignored), so the server never fetches an address the user typed.
  - **Checks before downloading** (error status otherwise): not a live stream, has a length, **at most 60 min** (`MAX_SECONDS`).
  - **Format:** `bv*[height<=H]+ba/b[height<=H]`, merged to mp4 with the app's ffmpeg (`FFMPEG_BIN`). `yt-dlp` is imported only when a fetch starts, so the server runs without it; a fetch then fails with "yt-dlp isn't installed".
- **`GET /v2/youtube/{fetch_id}`** (poll): `status` `checking` → `downloading` → `ready` or `error`, plus `title`, `duration`, `percent` (video and audio counted together), `error`, `url`, `height` (the requested cap). 404 once consumed or discarded. The state is saved, so a finished download is still there after a server restart; one that was still downloading then comes back as `error` ("interrupted by a server restart").
- **`GET /v2/youtube/{fetch_id}/video`**: the file once `ready` (range requests work, so seeking does).
- **`DELETE /v2/youtube/{fetch_id}`**: discards it; one still downloading is stopped by its progress hook.
- **On disk:** `storage/_youtube/<fetch_id>/video.mp4` and `fetch.json` (the record, written on every status change but not on progress ticks). A failed fetch keeps only `fetch.json`. Downloads nobody used are deleted after 24 h, whenever a new fetch starts.

### 1. Upload and diarize (`POST /v2/runs`)
- **Form fields:**
  - `file` (the video), **or** `fetch_id` of a `ready` YouTube download, exactly one of them. The download's file is moved into the run (saved as `input.mp4` / `original.mp4`), the run's name is the video's title, and `run.json` gets `source_url`;
  - `language`, the spoken language, required, a code from `/languages` → `asr`;
  - `range_start` / `range_end` (seconds), optional: the portion to process. A missing end means to the end of the video.
- **Errors:** 400 for an unknown language, an end that isn't after the start, neither or both of `file` and `fetch_id`, or a `fetch_id` that isn't ready. 500 if the ASR key is missing (checked now rather than after diarization).
- **Saving:** creates `storage/<run_id>/`. The upload is saved as `input<ext>`, or as `original<ext>` when a portion is given.
- **Returns at once** with status `uploaded`. In the background (`_diarize_step`), with the status at each stage:

| Status | What happens |
|---|---|
| `trimming` | only with a portion: `ffmpeg -ss … -t …`, re-encoded to `input.mp4` (exact cut). All times from here on are relative to the portion |
| `extracting_audio` | `audio.wav` (44.1 kHz stereo). `input_url` is added to the record from here on |
| `separating` | Demucs → `vocals.wav`, `bg_noise.wav` |
| `diarizing` | Nemotron-3-Diarization on `vocals_16k.wav` → cleaned turns → each speaker's gender (wav2vec2 age/gender model on up to 30 s of their speech, see [pipeline.md](pipeline.md) stage 4) → `diarization.json` |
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
  2. `asr.transcribe_chunks(..., progress=report)` cuts `chunks/<id>.wav` for those segments and sends one request at a time (see pipeline.md, stage 6, for retries and fatal errors).
  3. **After every segment,** `report()` replaces the record's `segments` and `asr_done`. The next poll shows that text.
  4. At the end, `chunks.json` holds the transcripts. `run.json` gets `stage: "transcribed"`, `asr_failed`, the ASR timing and the `target_language`. Without a target, the status becomes `transcribed` and the step ends.
  5. **With a target,** the status becomes `translating` and `_translate_step` runs in the same thread (below).
- **Failures:**
  - A segment whose request fails gets `error` (shown as "Transcription failed").
  - A fatal error (bad key, no credit) sets status `error` with `failed_at: "transcribing"`. The stage stays `diarized`, so the UI offers "Retry transcription".

### 3. Translation (`_translate_step`; also `POST /v2/runs/{id}/translate`)
- **Redo:** a body with **`"redo": true`** (allowed from `transcribed` on) clears every translation, check result and `translation_original` and translates and checks again, to the given or the saved target. The stage stays where it was; the dub and lip-sync are kept, marked outdated.
The same batching as the legacy pipeline: `translate.translate_chunks` (see pipeline.md, stage 7, for the request format, markers, bisecting and retries).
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
- **What it checks**, as issue tags per segment: `too_long`, `punctuation`, `broken_meaning` (a sentence cut across segments; it may move words between neighbouring segments of the **same speaker**, never across speakers), `mistranslation`, `too_literal` (word for word, so the intended meaning, idiom or tone is lost), `untranslated`. It keeps the existing script, register and code-mixing.
- **Length budget:** `max_chars = slot × 1.4 (TARGET_SPEED) × 14 chars/s (DEFAULT_CHARS_PER_SEC, per-language overrides in CHARS_PER_SEC)`, i.e. the longest translation that fits its slot at 1.4×, below the dub's 1.58× cap. The rate is an estimate; it can be tuned per language from dubbed runs (`tts_duration` vs translation length).
- **Windows:** the segments to check (those with a translation and no `review` yet, or a failed one) go **25 at a time** (`WINDOW`), one request after another. Each request also carries the **2 neighbouring segments on each side** (`CONTEXT`) as read-only context, so a sentence cut at a window edge is seen. Each segment is sent as `{id, speaker, slot_s, source, translation, chars, max_chars, editable}`.
- **Reply:** `{"edits": [{id, issues, translation, reason}]}`, only the segments it changes. Edits are dropped (and logged in `review_raw/dropped.json`) when the id isn't editable in that window, a segment is edited twice, no known issue is given, or the text is empty. A `too_long` rewrite that is longer than the original isn't applied; the segment keeps its translation, flagged, with a note.
- **Per segment:** `review = {issues, reason, model, changed, reviewed}` (`reviewed` = the edited text when `changed`; `issues` empty when it was fine), `translation_original` (the translation from before the check, set on the first edit), or `review_error`. **After every window,** `report()` replaces the record's `segments` and `review_done`.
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

### 4. Dub (`POST /v2/runs/{id}/dub`)
- **Body:** `{"voices": {"1": "Kavya", "2": "Amit"}, "strategy": "merged", "style": "news"}`. `style` is one of the API's 14 speaking styles (`tts.STYLES`, also in `/tts-options` as `styles`): `news`, `AIR style news`, `TV style news`, `educational lecture`, `single person narration audiobook`, `children's stories`, `advertisements`, `Customer Care`, `happy`, `sad`, `anger`, `fear`, `surprise`, `disgust`. Null or missing = the neutral reading (no style sent). One style for the whole dub. Speakers left out get a voice automatically (`tts.assign_voices`: a distinct voice of the speaker's detected gender, the target language's voices first; speakers of unknown gender get the remaining voices). The strategy defaults to the run's last one, else `vanilla`.
- **Errors:** 404 unknown run, 403 earlier (legacy) job, 409 if not `translated` / `dubbed` or a step is running, 400 for an unknown voice, speaker, strategy or style, 500 if the TTS key is missing.
- **A dubbed run can be dubbed again** (e.g. other voices): TTS is redone only for segments whose voice, style or text changed, or whose clip failed or is missing; then the dub is redone. With the same voices and style, no TTS requests are sent and only the fit is redone. The stage stays `dubbed` meanwhile.
- **In the background (`_dub_step`):**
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
     | `cadence` | `banded`'s units, with a wider speed floor: the fastest unit's needed speed **− 0.3** (`CADENCE_BAND`; the fastest counted as at most 1.58×, so the floor is at most 1.28×), and the TTS placed by **where the original speaker paused** (`_cadence_plan`, `_cadence_fill`). See below |

     A merged block can use its members' spare time and the gaps between them, so an overrunning segment next to a short one needs less speed-up; every segment in the block gets the block's speed.

     **`cadence`, step by step.** `banded` finds pauses only in the TTS and stretches them by their own length, so a TTS pause from translated punctuation can grow while the speaker on screen is talking, and the speaker's real pauses are talked through. `cadence` looks at both sides:
     1. **Speech / silence per 10 ms frame** (`_voiced`), for each TTS clip and for the original vocals (`vocals_16k.wav`) over the unit's span: frames below the 95th-percentile level − 35 dB (`PAUSE_DB`) are silent; silences under 50 ms inside speech count as speech (`MIN_SPEECH_BRIDGE_S`, plosives), then speech under 40 ms counts as silence (`MIN_NOISE_SPIKE_S`).
     2. **Trim:** each TTS clip's leading and trailing silence is cut to 20 ms (`EDGE_PAD_S`) before anything else, so its length, vanilla speed, gain and units (as `merged`) and the floor (as `banded`) all use the trimmed clip.
     3. **Pauses and speech progress:** TTS pauses of ≥ 0.12 s (`TTS_PAUSE_CANDIDATE_S`) and original pauses of ≥ 0.2 s (`ORIG_PAUSE_MIN_S`), not at the edges, plus one pause per boundary between the unit's segments on each side (the gap, widened over the silence around it; in the original, the gap counts as silence). Each pause gets `p`, the share of the unit's speech (silence excluded) before it. A TTS pause is **matched** if an original pause is within 0.12 in `p` (`PROGRESS_TOLERANCE`); a boundary matches the same boundary.
     4. **Compress:** if the unit is longer than its span, every unmatched TTS pause over 0.25 s (`UNMATCHED_TTS_PAUSE_THRESH_S`) shrinks to 0.15 s (`UNMATCHED_TTS_PAUSE_FLOOR_S`), silence taken from its middle. Then the unit's speed is set as in `banded` (needed speed, floor, 1.58× cap), with the floor 0.3 below the fastest unit's speed instead of 0.2 and the whole unit is sped up in one `atempo` pass.
     5. **Onset:** up to `min(original silence before the first word, 0.4 s, the unit's spare time)` (`ONSET_MAX_S`) of silence goes before the dub, so it starts when the speaker does.
     6. **Anchors:** dynamic programming picks a monotonic sequence of (TTS pause, original pause) pairs maximising Σ original pause length × (1 − |Δp| / 0.12) − 0.5 × |stretch speed − unit speed| (`SPEED_PENALTY`). Between two anchors, the stretch's needed speed is TTS length / original window; its speed is that, at least 1× and the floor, at most 1.58×. A stretch is allowed only if its needed speed is at most max(1.58×, the unit's) and its speed is within **0.85–1.20×** of the unit's (`LOCAL_SPEED_MIN_RATIO`, `LOCAL_SPEED_MAX_RATIO`). With no allowed anchors the unit is one stretch. Every stretch plays at the unit's speed; each anchor's pause grows (never shrinks, at most to 1.5 s, `STRETCH_MAX`) so the speech after it starts where the original's does.
     7. **Leftover time** (a unit still ending before its span) goes only to pauses **after the last anchor**, so the alignment holds: boundary gaps back toward the original's, matched pauses toward their original's length (both at most 1.5 s), then the rest by `k · w` (bisection): `w = max(x, y)²` up to 1.5 s for matched pauses (`x` its length, `y` the original's), `0.05 · x²` up to 0.3 s for unmatched ones (`UNMATCHED_STRETCH_WEIGHT`, `UNMATCHED_STRETCH_MAX_S`). Silence goes in the middle of each pause. Whatever is still missing stays as silence at the end (`end_gap`).
  3. **Mix:** the 24 kHz track → 44.1 kHz stereo, plus `bg_noise.wav` and, outside every segment, the original `vocals.wav` (laughter and reactions; `GAP_GAIN`, `GAP_GUARD`, `GAP_FADE`, see [pipeline.md](pipeline.md) stage 9), scaled down if it would clip → `dubbed_vocals.wav`, `dubbed_audio.wav`, and `dubbed.mp4` (video copied, dub as track 1 and the default, original audio as track 2).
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
          "min_speed": 1.0, "median_speed": 1.0, "max_speed": 1.31},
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
 "translation_failed": 0, "translation_requests": 1,
 "review": {"model": "google/gemma-4-31b-it", "requests": 1, "flagged": 5, "changed": 4, "failed": 0, "error": null}}
```

## UI ([ui/index.html](ui/index.html))

Single self-contained page, no external libraries. The look follows Apple's design language: SF-style system font, a soft pastel gradient mesh behind translucent, blurred panels (top bar, sidebar, cards), large rounded corners, pill buttons and a blue-to-violet gradient accent. It is **light by default**; the ☀/☾ button in the top bar switches to a dark variant and remembers the choice (`localStorage`). The previous design is kept as `ui/index.backup.html`.

**Material 3 Expressive variant:** `ui/m3.html`, served at `/m3.html`. Same markup, script and endpoints as `index.html` (it is a copy with its own stylesheet), so a change to the page's behaviour has to be made in both. It loads Google Sans (regular, medium, semibold, bold; used for all text, no width or optical axes) and Material Symbols Rounded from Google Fonts (system fonts if offline; icons then show as their names). Design: M3 tonal colour roles for light and dark, with neutral black-and-white surfaces (only the primary, secondary and tertiary roles take the scheme's hue), in six **colour schemes** picked from the palette button in the top bar (Violet, the default; Lagoon; Forest; Citrus; Sunset; Rose; each sets `data-scheme` on `<html>` and is remembered in `localStorage`, applied before first paint; a saved scheme that no longer exists falls back to Violet), the expressive shape set (scalloped "cookie" / "sunny" shapes on the logo, drop zone and background), pill buttons that square off while pressed, spring motion, a morphing loading indicator, a wavy progress bar, an extended FAB for **New video**, past-run names that wrap and clip at two lines, a sidebar with no visible scrollbar and a sticky "Past runs" heading, and a run view where the page scrolls the segments panel as a whole (the action area, the segments and the texts below it) while the top bar and the left column (video, speaker timeline) stay in place; on narrow screens the left column scrolls with the page. Respects `prefers-reduced-motion`.

- **Top bar:** brand, a step tracker **Upload → Diarize → Transcribe → Translate → Dub**, the theme button, and **+ New video**. There is no link to the legacy UI any more; `ui/legacy.html` is still served at `/legacy.html`.
- **Step tracker:** the translation check, now a stage of its own, still counts as part of Translate while it runs.
- **Step tracker states:** done ✓, running (spinner), waiting for you (filled accent), failed (!).
- **Past runs sidebar:**
  - every run with its name, date, language, segment count, portion and a status pill (Processing / Diarized / Transcribing / Transcribed / Translating / Checking translation / Translated / Generating speech / Mixing dub / Dubbed / Failed);
  - click to open; the open run is highlighted;
  - refreshed when a run changes stage, every 4 s while any run is processing, or with ↻;
  - on narrow screens it slides in from ☰.
- **Redo a stage:** a collapsed **Redo a stage** group at the bottom of the action area (not for earlier jobs). **Redo transcription** (with a language picker, after a confirmation) and, once translated, **Redo translation** (with a target picker). The dub and lip-sync already have **Dub again** and **Lip-sync again**. Results after a redone stage show an **outdated** pill until they are run again.
- **Upload view:**
  - a drag-and-drop zone, and under it **Or use a YouTube link**: a URL box, a resolution list (720p, 480p, 360p, 240p, 144p) and **Download**. A progress bar and the title show while it downloads; errors (bad link, too long, live, unavailable) show under the box.
  - once a file is chosen or a download is ready: the video preview and a settings card. A download plays from `/v2/youtube/<id>/video`, so **Set to playhead** works as for an upload. **Choose another file** on a download discards it and returns to the drop zone and link box.
  - **Spoken language** (required), and **Portion to process**: "From" / "To" in seconds, each with "Set to playhead", a bar showing the selection (click it to seek), and "Whole video". The end must be at least 0.5 s after the start.
  - **Upload & diarize** shows upload progress (XHR), then opens the run. For a download the button reads **Start & diarize** (no upload to show).
- **Run view, header:** name, language / portion / date, the status pill, **⤓ Dubbed MP4** (or **⤓ Lip-synced MP4**) and **Delete**.
  - **⤓ Dubbed MP4** appears once the run is dubbed and downloads `dubbed_video_url` (with `?v=<dub timing>` so a re-dub isn't served from cache) as `<run name>_<target language>.mp4`. It plays the dub by default; the original audio is the second track. Once lip-synced it becomes **⤓ Lip-synced MP4**: `lipsync_video_url` (`?v=<lipsync timing>`) as `<run name>_<target language>_lipsynced.mp4`. It's disabled while a step runs, since a re-dub rewrites the file.
  - Delete asks for confirmation, then removes the run and returns to the upload view. It's hidden for earlier jobs and disabled while a step runs.
- **Run view, left:**
  - The left column stays in place while the right side (action area and segments) scrolls with the page, and the top bar stays pinned. Narrow screens scroll everything together.
  - **Video.** Without a portion it plays from the local file at once; with one, from the server's cut once it exists. Once lip-synced, `lipsynced.mp4` plays instead.
  - **Audio switch** (once dubbed): **Original / Dubbed**. In Dubbed mode the video is muted and `dubbed_audio.wav` plays in a hidden `<audio>` kept in sync (play, pause, seek, rate, volume; re-synced when more than 0.25 s off). With the lip-synced video, the video is always muted and the hidden `<audio>` plays `dubbed_audio.wav` or, in Original mode, the audio of `input_url`.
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
    - `translated`: ✓ Transcribed and ✓ Translated, each with count, time and failures (Translated adds "checked by <model>: n edited, m flagged", failures, or "check failed"). For a translated run (target ≠ spoken language) a **Translation check** block: state ("Not checked yet" / "n of m checked"), **Edit prompt** (opens a dialog with the run's system prompt in a text area, **Load default**, **Cancel**, **Save**; a custom prompt shows "· custom" on the button) and **Check translation** / **Retry check** / **Re-run check** (`POST /review`; re-running asks first, since it undoes the check's edits). Then a **voice picker** (one dropdown per speaker, every voice grouped by its recording language, the target language first, marked F / M; preset to the suggested voices, which follow each speaker's detected gender. A speaker whose gender is unknown shows "(gender unknown)" and "Choose a voice…", and **Dub** stays disabled until every speaker has a voice), a **Speaking style** picker (Neutral or one of the 14 styles; preset to the last dub's), a **Fitting** picker (`vanilla` / `merged` / `banded` / `banded_fine` / `cadence`, with the strategy's description below it) and **Dub · <target>**.
    - `synthesizing`: a bar **Generating speech** with `done / total`. `dubbing`: "Fitting and mixing the dub" with a spinner.
    - `dubbed`: ✓ Dubbed · <strategy> (· <style>) with how many segments were sped up, min–max and median speed, merged blocks, failures, and links to `dubbed.mp4` and `dubbed_audio.wav`. The **Fitting** picker with **Refit** (enabled when another strategy is picked; no API requests), and the voice and style pickers with **Dub again** (TTS redone for segments whose voice or style changed, with the picked strategy). A new style always needs Dub again, since it changes the TTS audio. A **Lip-sync** button (Lip-sync again / Retry lip-sync). Once lip-synced: ✓ Lip-synced with parts kept, synced seconds, parts left as the original, time, and links to `lipsynced.mp4` (open / download).
    - `lipsync_queued` / `lipsync_analysing` / `lipsyncing`: the dub rows, then "Waiting for the GPU" or "Finding who is speaking" (spinner), then a **progress bar** of seconds of video done, labelled with the stage and part ("Lip-syncing part 2 of 6", "Checking…", "Putting the video together") and the time left. The run's pill shows Waiting for GPU / Lip-syncing, then Lip-synced.
    - After a failed dub: the error plus **Retry dub**.
    - `transcribed` (no target, or a failed translation): ✓ Transcribed plus a **Translate to** picker and **Translate** / **Retry translation** with the error. Not for earlier jobs.
    - After a failed transcription: the error plus **Retry transcription**.
  - **Segment text:** "Not transcribed yet" before ASR, a shimmering placeholder while waiting, the transcript the moment it arrives (briefly highlighted), "(no speech recognised)" for empty text, or "Transcription failed" with the error as a tooltip.
  - **Segment translation:** a second line under the transcript (accent colour, left rule). A shimmering placeholder while its batch is pending, the translation the moment its batch arrives (briefly highlighted), or "Translation failed" with the error as a tooltip. Hidden for segments with no text and before translation.
  - **Segment check line** (under the translation, only for segments with issues or a failed check): a tag **Edited** / **Original kept** / **Flagged** (an unapplied too-long rewrite), the issue tags (too long, punctuation, broken sentence, mistranslation, too literal, untranslated), **Revert** / **Use edit** (switches with `POST /segments/{id}/translation`; on a dubbed run a toast says to dub again), the reason, and the other version (the original struck through, or the unused edit). "Check failed" with the error as a tooltip.
  - **Segment dub line:** "Generating speech…" while pending; then ▶ (plays that segment's TTS clip, before speed-up), the voice, a **speed badge** (`1.00×` green, up to `1.30×` amber, above red) and "TTS 6.2 s → slot 5.0 s". The badge appears as soon as the clip arrives (computed from its length) and is replaced by the applied speed after the mix. In a merged block the line adds "block of N" and, when it differs, "(alone 1.24×)": the speed the segment would need on its own. With `banded` / `banded_fine` / `cadence`, also "(needs 1.10×)" when the floor raised it, "pauses +0.62 s" and "ends 0.30 s early" when the stretch couldn't fill the slot; the summary shows the floor. With `cadence`, also "2 pause(s) aligned", "pauses −0.45 s" (unmatched pauses shortened, over 0.05 s) and "trimmed 0.24 s" (edge silence, over 0.05 s). "Speech failed" / "Dub failed" with the error as a tooltip.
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
├── lipsync/           # plan.json, clips/ (crops, per-range audio, synced clips), clips.json, progress.json, logs, work dirs
├── lipsynced.mp4      # dubbed.mp4 with the kept lip-synced parts pasted in
└── chunks/0000.wav …  # per-segment audio sent to ASR
```

## Limitations
- **Polling, not push:** the UI polls about every 0.8 s, so a transcript shows up within a second of its request returning.
- **One request at a time:** ASR sends one request at a time (the API rate-limits), so segments arrive one by one, a few seconds apart. Translation starts only once ASR has finished, and arrives batch by batch (a batch holds only a few segments, so even a short video takes several).
- **The check's length budget is an estimate:** a fixed 14 characters per second for every language until `CHARS_PER_SEC` is tuned, so it can over- or under-trim some languages.
- **Speed-ups only:** clips are only sped up (per segment, or per merged block). Speeds are capped at 1.58× (`MAX_SPEED`), so a long translation in a short slot runs past its slot into the next one; a short one leaves silence after it (`banded` / `banded_fine` fill some of it by stretching pauses). TTS edge silence counts toward the clip length.
- **TTS one request at a time,** so a long video takes a while; the per-segment progress shows it.
- **One target per run:** re-translating into another language isn't offered; `POST /translate` only acts on a `transcribed` run.
- **No restart recovery:** a server restart during a step loses that step. Partial ASR and translation results aren't saved until each part finishes.
- **Speakers aren't named:** they're numbered 1..n in order of first appearance.
- **Re-encoded portions:** a picked portion is re-encoded (libx264 CRF 18).
