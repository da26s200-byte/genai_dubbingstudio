# Pipeline

Living description of what the pipeline currently does. Update this file whenever the pipeline changes.

_Last updated: 2026-10-20 (new dub fitting: compress pauses → borrow silence → one global speed → quadratic pause stretch; debug panel to re-fit runs without API calls)_

## Overview

A FastAPI backend ([backend/main.py](backend/main.py), [backend/diarization.py](backend/diarization.py)) takes an uploaded video and:

1. extracts its audio,
2. separates it with Demucs into **vocals** and **bg_noise** (all non-vocal stems summed),
3. diarizes the vocals with pyannote (who speaks when),
4. detects every pause in the vocals and records them, then cuts the turns into **ASR chunks**: single-speaker, at most 18 s each, cut at pauses,
5. transcribes each chunk with the hosted **Bodhan Indic-Transcribe** API, in the language the user picked,
6. translates the transcripts with the hosted **Bodhan translate** API into the target language the user picked, several chunks per request,
7. reads each translated chunk aloud with the hosted **Bodhan TTS** API (`indic-speak`), one voice per speaker, one request per chunk,
8. fits each TTS clip to its chunk's time slot. That means compressing pauses, borrowing nearby silence, **one global speed-up**, then quadratic pause stretching for clips that end early. It then mixes the dub with `bg_noise.wav` and writes `dubbed.mp4` with **both the original and the translated audio tracks**. The UI can switch between them, and a **debug panel** re-fits a finished run with other settings, without API calls.

The same server also hosts the test UI from `ui/` at `/`.

```
video ─► ffmpeg ─► audio.wav ─► Demucs htdemucs ─┬─► vocals.wav ─► ffmpeg 16k mono ─► vocals_16k.wav
 (input.*)       44.1k stereo    (4 stems)       │                                        │
                                                 └─► bg_noise.wav (drums+bass+other)      ▼
                                                                          pyannote 3.1 diarization
                                                                                          │
                                                       flatten ─► clean ─► relabel ─► diarization.json
                                                                                          │
                                          energy envelope ─► pause detection ─► pauses.json
                                                                                          │
                                                  chunking (runs, greedy cut at last ≥1s pause, 18s cap)
                                                                                          ▼
                                                        chunks/<id>.wav ─► Bodhan API (one at a time)
                                                                                          ▼
                                                                              chunks.json (with text)
                                                                                          │
                                       batches of ≤30 chunks / ≤4000 chars ─► Bodhan /translate (one at a time)
                                                                                          ▼
                                                                     chunks.json (with text + translation)
                                                                                          │
                                         one request per chunk ─► Bodhan /v1/audio/speech (one at a time)
                                                                                          ▼
                                                                    tts/<id>.wav (24 kHz mono) + chunks.json
                                                                                          │
   per chunk: RMS pauses (incl. word gaps) ─► compress pauses ─► borrow ≤1s silence ─► needed speed
   global speed S = max(needed) ─► every clip: atempo S; early clips: stretch pauses k·p² ─► pad/trim ─► gain match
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
| Device | `cuda` if available, otherwise `cpu` (Demucs and pyannote both use it) |
| CORS | Fully open (`*` for origins, methods and headers) |
| Job registry | In-memory dict `jobs: {job_id: {...}}`, lost on restart |
| Separator | `demucs.api.Separator(model="htdemucs")`, loaded lazily on the first request and then reused |
| Diarizer | `pyannote/speaker-diarization-3.1`, loaded lazily on first use and reused. Needs the `HF_TOKEN` env var and accepted model terms on Hugging Face. pyannote is imported lazily, so the server starts without it |
| ASR | Hosted Bodhan API ([backend/asr.py](backend/asr.py)), model `indic-transcribe` |
| Translation | Hosted Bodhan API ([backend/translate.py](backend/translate.py)), `POST https://api.bodhan.ai/v1/chat/completions` with `model=indic-translate`. Uses the same retry settings as ASR |
| TTS | Hosted Bodhan API ([backend/tts.py](backend/tts.py)), `POST https://api.bodhan.ai/v1/audio/speech` with `model=indic-speak`. Uses the same retry settings as ASR |
| Bodhan keys | ASR, translation and TTS use **separate keys**. `asr.api_key(service)` reads the env var `BODHAN_ASR_KEY` / `BODHAN_TRANSLATE_KEY` / `BODHAN_TTS_KEY` if set, otherwise the `asr:<key>` / `translate:<key>` / `tts:<key>` line in `bodhan.txt` in the project root. All three are checked at the start of each upload |

## Stages

### 1. Upload (`POST /upload`)
- Takes a multipart file field named `file` and two **required** form fields: `language`, the spoken language (a code from `asr.LANGUAGES`), and `target_language`, the language to translate into (a code from `translate.LANGUAGES`).
- Optional form fields: `voice`, a TTS voice name for Speaker #1 (empty means automatic), and `style`, a TTS delivery style (empty means neutral).
- Before saving anything, it returns 400 if either language isn't supported or the voice or style is unknown, and 500 if any Bodhan key (ASR, translate or TTS) can't be found.
- Creates a job ID with `uuid4().hex` and the folder `storage/<job_id>/`.
- Saves the upload as `input<ext>`, keeping the original extension (`.mp4` if there is none).
- Sets the job status to `uploaded`.
- Calls `process()` **synchronously**, so the HTTP request blocks until everything below finishes.

### 2. Audio extraction (status `extracting_audio`)
- Runs `ffmpeg -y -i input.* -ac 2 -ar 44100 audio.wav`.
- Output: `audio.wav`, stereo, 44.1 kHz. A failing ffmpeg run raises an error.

### 3. Source separation (status `separating`)
- `separator.separate_audio_file(audio.wav)` returns the stems `drums`, `bass`, `other`, `vocals`.
- `vocals.wav` is the `vocals` stem. `bg_noise.wav` is the sum of the other three. Both are 44.1 kHz.
- `elapsed_seconds` times the separation step only (it includes the model load on the first request).

### 4. Diarization (status `diarizing`, `diarize_vocals`)
1. **Downsample:** `vocals.wav` → `vocals_16k.wav` (mono, 16 kHz, pcm_s16le). This file is reused later for ASR and for the energy-based cut fallback.
2. **Run pyannote** on `vocals_16k.wav`, with no speaker count given. Output is a list of `(speaker label, start, end)`.
3. **Flatten** to one label per moment. Sorted by start, a partial overlap is cut at the midpoint of the overlap. A segment fully inside the previous one is dropped.
4. **Clean:**
   - drop segments shorter than **0.3 s**;
   - drop a segment shorter than **0.5 s** when the segments on both sides belong to the same other speaker. It is treated as a pause in that speaker's turn, and the surrounding speaker keeps the label.
5. **Relabel** speakers as `1..n` in order of first appearance.
6. Write `diarization.json`:
   ```json
   {"num_speakers": 2, "turns": [{"speaker": 1, "start": 0.52, "end": 7.9}, ...]}
   ```

### 5. Pauses and ASR chunking (status `chunking`, `make_chunks`)
Turns the cleaned turns into chunks of at most 18 s. Chunks are kept as long as possible, because the ASR API is rate-limited and every chunk is one request. Thresholds are constants at the top of [backend/diarization.py](backend/diarization.py).

| Constant | Value | Meaning |
|---|---|---|
| `LONG_PAUSE` | 2.0 s | A same-speaker gap (between pyannote turns) at least this long ends a run |
| `MAX_CHUNK` | 18 s | Runs longer than this are split. No chunk's speech span exceeds it (18.3 s with padding, under the API's 30 s limit) |
| `CUT_PAUSE` | 1.0 s | A long run is cut at the **last** pause at least this long that starts within `MAX_CHUNK` |
| `MIN_PAUSE` | 0.5 s | Silent stretches at least this long are recorded as pauses |
| `MIN_HEAD` | 1.0 s | A chunk never ends less than this far after its start |
| `SILENCE_DB` | -30 dB | Frames this far below the **whole file's** 95th-percentile level count as silence |
| `PAD` | 0.15 s | Padding added each side for the ASR cut |
| `SUSTAIN` | 0.2 s | Averaging window for the no-pause fallback |
| `FALLBACK_WINDOW` | 6 s | The no-pause fallback searches the last this-many seconds before the 18 s limit |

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
2. **Runs.** Consecutive same-speaker turns are joined into one span (first start to last end, internal gaps included). A speaker change or a gap of at least `LONG_PAUSE` between pyannote turns starts a new run.
3. **Short runs pass straight through.** A run whose span is at most `MAX_CHUNK` becomes a single chunk.
4. **Greedy split (`_split` / `_cut_point`)** for longer runs. Starting at the run start, repeat while what's left is longer than `MAX_CHUNK`:
   - **Candidates:** pauses that start between `start + MIN_HEAD` and `start + MAX_CHUNK`, and end before the run ends.
   - **Cut at the last candidate of at least `CUT_PAUSE` (1 s)**, so the chunk is as long as possible.
   - **If none is that long:** cut at the longest candidate (latest on ties).
   - **If there are no candidates at all:** cut at the lowest `SUSTAIN`-averaged energy in the last `FALLBACK_WINDOW` (12–18 s after `start`).
   - **At a pause:** the chunk ends where the pause starts, and the next chunk starts where it ends, so the pause belongs to neither chunk. At a fallback point, the two chunks touch.
5. **Padding.** Each chunk gets `cut_start` / `cut_end` = `start - PAD` / `end + PAD`. The padding is limited to the midpoint of the gap to the neighbouring chunk (any speaker) and clamped to `[0, audio duration]`.

Chunk lengths: at most 18 s of speech span. Runs over 18 s usually produce chunks of about 12–18 s, ending at a pause of 1 s or more. Short runs, such as a 0.6 s turn by another speaker, still become their own chunk.

The history and reasoning behind the chunking rules are in [chunking_strategy.md](chunking_strategy.md).

`chunks.json` (also returned inline in the job record):
```json
[{"id": 3, "speaker": 2, "start": 41.2, "end": 58.9, "cut_start": 41.05, "cut_end": 59.05, "text": null}]
```
`start` / `end` are the speech span (used for display and timing). `cut_start` / `cut_end` are what to cut from `vocals_16k.wav` for ASR. `text` is filled in by stage 6.

### 6. ASR (status `transcribing`, `asr.transcribe_chunks`)
1. **Cut audio:** each chunk's `[cut_start, cut_end]` of `vocals_16k.wav` is written to `chunks/<id>.wav` (16 kHz mono PCM16, zero-padded id, e.g. `0007.wav`). The files are kept for debugging.
2. **Transcribe:** each file is sent to `POST https://api.bodhan.ai/v1/audio/transcriptions` with `model=indic-transcribe`, `language=<user's choice>` and a bearer-token key. Requests are sent **one at a time** (`WORKERS = 1`), with a 60 s timeout each. 4 in parallel hit the API's rate limit: 21 of 37 chunks failed with 429. The API accepts up to 30 s of audio per request, and chunks are at most 18.3 s including padding.
3. **Errors:**
   - 429, 5xx and network errors are retried up to 5 times, waiting 5, 10, 20, 40 and 60 s (capped at `MAX_WAIT`). If the server sends a `Retry-After` header, that value is used instead (still capped at 60 s).
   - The Bodhan dashboard logs successful requests as `openai/indic-transcribe` and requests throttled at the gateway as `indic-transcribe`. It's the same model.
   - 401, 402 or 403 (key or credit problem) fails the **whole job**.
   - Any other failure only fails that chunk: `text` becomes `null` and an `error` field holds the message.
4. `chunks.json` is rewritten with the text (UTF-8, native script).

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
   - If `target_language` equals `language`, the text is copied and no requests are made.
2. **Batching (rate limits and context).** Consecutive chunks are packed into batches of at most `MAX_BATCH_CHUNKS` = 30 chunks and `MAX_BATCH_CHARS` = 4000 characters of source text.
   - **Context:** the model's context window is 32K tokens for input plus output. 4000 characters stays far below that even for Indic scripts, which use more tokens per character than English.
   - **Rate limits:** a 10-minute video is usually 2–5 requests instead of one per chunk. The model also sees neighbouring sentences, so the translation has context.
3. **Markers.** Each chunk in a batch is sent as one line `[i] <text>`, with lines separated by blank lines. A single-chunk batch is sent without a marker.
4. **Mapping back (`_parse`):** the output is split on the `[i]` markers. Every marker `1..n` must appear exactly once, and there can be no text before the first marker. Lines without a marker are joined onto the previous chunk.
5. **Bisecting.** The batch is split in half and each half retried (recursively, down to single chunks) when any of these happen:
   - the markers don't map back cleanly;
   - the response has `truncated: true`;
   - the API returns 413 (payload too large).

   If a single chunk still fails, it gets a `translation_error`.
6. **Errors and retries:**
   - **Retries:** 429, 5xx and network errors are retried exactly like ASR (5 retries, waits of 5–60 s, `Retry-After` honoured). Retries count against the API's request limit.
   - **Fails the whole job:** 401 (bad key) or `unsupported_language`.
   - **Fails only the batch's chunks:** any other 4xx, or retries running out. Those chunks get a `translation_error`, and the batch isn't bisected, because that would only add more requests.
7. **Rate-limit headers:** the API publishes its limits in `x-ratelimit-limit-requests` and `x-ratelimit-limit-parallel-requests`. Their latest values are returned as `translation_rate_limits`.
8. `chunks.json` is rewritten with `translation` (and `translation_error` where one occurred) on every chunk.
9. **Raw responses** are stored for every attempt, including retries, failed requests and split batches, in `translation_raw/<attempt>.json`, numbered from `0001` in the order sent. Each file holds:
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
   - **User's choice:** if the user picked a voice, Speaker #1 (the first to speak, usually the main speaker) gets it. The other speakers are assigned automatically from the rest.
   - **Order:** the target language's own voices come first, alternating female and male. For Hindi that's Kavya → Amit → Suhani.
   - **More speakers than voices:** every other voice is used next, in table order. Any voice can read any language.
   - **English target:** there are no English-recorded voices, so it uses the Hindi pool (`FALLBACK_LANG`).
   - Speaker gender isn't known from diarization, so the voice's gender may not match the speaker.
2. **Language and style:** `instructions` = `{"lang": <target_language>}`, plus `"style": <style>` when the user picked one. Without a style, the voice gives its neutral reading. Styles (`tts.STYLES`): AIR style news, Customer Care, TV style news, advertisements, anger, children's stories, disgust, educational lecture, fear, happy, news, sad, single person narration audiobook, surprise. The same style applies to every speaker.
3. **One request per chunk, one at a time:** the input is the chunk's `translation`. Chunks are at most 18 s of source speech, which fits the API's "a sentence or two, about 30 s" guidance. Chunks without a translation are skipped.
4. **Errors and retries:**
   - **Retries:** 429, 5xx and network errors are retried exactly like ASR (5 retries, waits of 5–60 s, `Retry-After` honoured).
   - **Fails the whole job:** 401, 402 or 403.
   - **Fails only that chunk:** any other error, or a 200 whose body isn't a WAV. The chunk gets a `tts_error`.
5. **Output:** `tts/<id>.wav` (zero-padded id, the same numbering as `chunks/`). Each chunk gains:
   - `tts_file`: the relative path, or `null`;
   - `tts_voice`;
   - `tts_duration`: seconds of generated speech. Comparing it with `end - start`, the chunk's slot in the video, shows where the dub would overrun.
   `chunks.json` is rewritten.

Voices table (female / male): as Prastuti/Ankur, bn Ishita/Sourav, brx Gwrbw/Sansuma, doi Preeti/Sham, gu Dhara/Parth, hi Kavya, Suhani/Amit, kn Deepika/Adarsh, kok Anjali/Sandeep, ks Zoon/Ishfaq, mai Vaidehi/Madhukar, ml Lakshmi/Kiran, mni Thoibi/Chaoba, mr Anagha/Chinmay, ne Srijana/Sagar, or Itishree/Akash, pa Kaur/Manpreet, sa Bharati/Aryaman, sat Phulmani/Sibu, sd Moomal/Rano, ta Anitha/Arun, te Sravani/Vamsi, ur Saba/Zaid. Every translation target language (23) is also a TTS language.

### 9. Dubbing (status `dubbing`, `dubbing.build_dub`)
Turns the per-chunk TTS clips into a dubbed soundtrack and video. It works only from files already on disk (`tts/<id>.wav`, `chunks.json`, `vocals_16k.wav`, `bg_noise.wav`) and makes **no API requests**, so it can be re-run with other settings from the debug panel. Everything uses numpy, the `wave` module and the bundled ffmpeg, so there are no new dependencies.

All fitting settings are in `FitParams` in [backend/dubbing.py](backend/dubbing.py):

| Param | Default | Meaning |
|---|---|---|
| `silence_db` | -35 dB | TTS frames this far below the clip's 95th-percentile level are silent |
| `min_gap` | 0.05 s | Silent stretches at least this long are pauses, **including gaps between words** |
| `compress_factor` | 4× | A pause can shrink to 1/4 of its length … |
| `compress_max_cut` | 0.3 s | … but loses at most 300 ms |
| `borrow_max` | 1.0 s | A chunk may run at most this far into the silence after / before its slot |
| `speed_quantile` | 1.0 | The global speed is this quantile of the speeds chunks need. 1.0 means the highest |
| `max_speed` | 2.0× | Cap on the global and per-chunk speed-up. Beyond it the clip is cut |
| `stretch_power` | 2 | In clips that end early, each pause grows by `k · p^power`. 2 means quadratic |
| `stretch_max_pause` | 1.5 s | Stretching never takes a pause beyond this |

**1. Analyse each stored clip (`_analyse`).**
- Compute 10 ms-frame RMS of the TTS audio, smoothed over 30 ms.
- Frames below the `silence_db` threshold are silent.
- Leading and trailing silence is trimmed, always.
- Each internal silent stretch of at least `min_gap` is a pause. The clip becomes speech pieces with resizable pauses between them.
- `compressible` is the total each pause could lose: `min(compress_max_cut, p · (1 − 1/compress_factor))`.

**2. Borrowable silence (`_borrowable`).** A chunk may extend into the gap after and before its slot, at most `borrow_max` on each side.
- A gap between two chunks is split in half, so neighbours never collide.
- The gap before the first chunk and after the last one belong to that chunk entirely.

**3. One global speed.**
- Each chunk needs `needed = (length − compressible) / (slot + borrowable before + after)`.
- The global speed `S` is the `speed_quantile` of these (by default the highest), clamped to `[1, max_speed]`.
- **Every** chunk is sped up by `S`, so the speaking rate is the same across the video.

**4. Fit each clip (`_render`).** The slot is the chunk's speech span `end − start`. The clip should be `S · slot` long *before* speeding up.
- **Too long:**
  1. Compress pauses, proportionally to each one's room, up to the limits above.
  2. If it still overruns at speed `S`, borrow silence: after the slot first, then before it.
  3. Only if `S` was capped below what this chunk needs, speed this chunk up further, up to `max_speed`.
  4. Anything still left over is cut with a 30 ms fade.
- **Too short** (most clips once `S` is set by the longest one): stretch pauses with `added = k · p^stretch_power`.
  - The single `k` is solved by bisection so the clip exactly fills the slot. Each pause is capped at `stretch_max_pause`.
  - With the quadratic, short gaps between words barely move and longer pauses absorb most of the time.
  - If every pause hits its cap (or there are no pauses), the rest is padded with silence at the end.
- **Then** apply ffmpeg `atempo` at the clip's speed (pitch is kept; chains are split into stages of 0.5–2.0) and pad or trim to exactly the window: the slot plus any borrowed silence.
- **Placement:** the clip starts at `start − borrowed_before`.

**5. Loudness.** Each fitted clip is scaled so its speech level (95th-percentile frame RMS) matches the original vocals in the same slot (`vocals_16k.wav`), with the gain clamped to `GAIN_RANGE` (0.25–4×). The dub then sits at the original speaker's level against the background.

**6. Timeline and sample rates.**
- Fitted clips are saved to `dub/<id>.wav` (24 kHz mono) and placed at `start − borrowed_before` on a silent 24 kHz track the length of the video.
- The track is resampled with ffmpeg to **44.1 kHz** and duplicated to **stereo**, which matches `bg_noise.wav`. That's saved as `dubbed_vocals.wav`.
- **Mix:** `bg_noise.wav` (decoded by ffmpeg to 44.1 kHz stereo) is added. If the mix would clip, the whole mix is scaled down rather than clipped. Saved as `dubbed_audio.wav`.

**7. Video (`dubbed.mp4`).** ffmpeg copies the input video stream unchanged and adds two AAC audio tracks:
- track 0, titled **Original**, is the default;
- track 1 is titled **Translated**.

Video players such as VLC can switch between them.

**8. Recorded per chunk** in `chunks.json` as `dub`:
```json
{"tts_seconds": 13.8, "edge_silence_trimmed": 0.4, "slot_seconds": 9.3, "pause_count": 21,
 "pauses_before": 1.94, "pauses_after": 0.9, "stretch_k": null, "borrowed_before": 0.0, "borrowed_after": 0.6,
 "speed": 1.45, "end_pad": 0.0, "cut": 0.0, "needed_speed": 1.38, "gain": 2.3}
```
`stretch_k` is set only when pauses were stretched. If fitting fails, the chunk gets a `dub_error`. Chunks without TTS, and anything outside chunks, are silent in the dub track. The background still plays there.

The job's `dub` field summarises this: `global_speed`, `fitted`, `failed`, `max_speed_used`, `borrowed`, `padded` (> 0.05 s), `cut`, and the `params` used.

**9. Debug refit.** From the UI's Debug panel, `POST /debug/refit/{job_id}` re-runs only this stage with edited `FitParams`, from the stored TTS clips.
- Outputs go to `<job>/debug/`: `dub/`, `dubbed_audio.wav`, `dubbed_vocals.wav`, and optionally `dubbed.mp4`. It also writes `params.json` (the params used) and `fit.json` (per-chunk fits and stats).
- The run's own outputs and `chunks.json` are not changed.

### 10. Completion (status `done`)
The job record (also the `/upload` response):
```json
{
  "status": "done",
  "job_id": "<job_id>",
  "language": "hi",
  "target_language": "en",
  "elapsed_seconds": 12.34,
  "diarization_seconds": 20.1,
  "asr_seconds": 25.3,
  "asr_failed": 0,
  "translation_seconds": 14.2,
  "translation_failed": 0,
  "translation_requests": 3,
  "translation_rate_limits": {"x-ratelimit-limit-requests": "...", "x-ratelimit-limit-parallel-requests": "..."},
  "tts_seconds": 95.0,
  "tts_failed": 0,
  "tts_voices": {"1": "Kavya", "2": "Amit"},
  "tts_style": "educational lecture",
  "dub_seconds": 6.8,
  "dub": {"global_speed": 1.45, "fitted": 40, "failed": 0, "max_speed_used": 1.45, "borrowed": 6, "padded": 3, "cut": 0, "params": {...}},
  "dubbed_audio_url": "/download/<job_id>/dubbed_audio",
  "dubbed_vocals_url": "/download/<job_id>/dubbed_vocals",
  "dubbed_video_url": "/download/<job_id>/dubbed_video",
  "vocals_url": "/download/<job_id>/vocals",
  "bg_noise_url": "/download/<job_id>/bg_noise",
  "diarization_url": "/download/<job_id>/diarization",
  "chunks_url": "/download/<job_id>/chunks",
  "pauses_url": "/download/<job_id>/pauses",
  "num_speakers": 2,
  "chunks": [ ... ]
}
```
On any exception the status becomes `{"status": "error", "error": "<msg>"}` and the endpoint returns HTTP 500.

## Other endpoints

| Endpoint | Behaviour |
|---|---|
| `GET /languages` | `{"asr": [{"code": "hi", "name": "Hindi"}, ...], "translation": [...]}`: the spoken languages ASR accepts, and the translation targets. The UI builds both dropdowns from this |
| `GET /tts-options` | `{"voices": {"hi": {"female": ["Kavya", "Suhani"], "male": ["Amit"]}, ...}, "fallback_lang": "hi", "styles": [...]}`. The UI builds the voice and style dropdowns from this |
| `GET /status/{job_id}` | Returns the in-memory job record, or 404 if the ID is unknown |
| `GET /download/{job_id}/{stem}` | `stem` is `input` (the original upload), `vocals`, `bg_noise`, `dubbed_audio` or `dubbed_vocals` (served as `audio/wav`), `dubbed_video` (`dubbed.mp4`, `video/mp4`), or `diarization`, `chunks` or `pauses` (served as `application/json`). Anything else gives 400. A missing file gives 404 |
| `GET /download/{job_id}/tts/{chunk_id}` | The generated speech for one chunk (`tts/<id>.wav`, `audio/wav`), or 404 |
| `GET /debug/jobs` | Up to 20 finished runs that have stored TTS clips, newest first: `[{job_id, modified, chunks}]`. Read from `storage/`, so it works after a restart |
| `GET /debug/job/{job_id}` | A run's `chunks` (with the pipeline's fit), the `defaults` of `FitParams`, `last_params` (from the last refit, or null), `input_url`, `dubbed_audio_url` and `debug_audio_url` |
| `POST /debug/refit/{job_id}` | Body `{"params": {...partial FitParams}, "write_video": false}`. Re-runs dubbing only, into `<job>/debug/`, with no API calls. Returns `stats`, `seconds`, `chunks` (with the new `dub` fits) and `dubbed_audio_url`/`dubbed_video_url` (cache-busted) |
| `GET /debug/file/{job_id}/{name}` | A file from `<job>/debug/`: `dubbed_audio.wav`, `dubbed_vocals.wav`, `dubbed.mp4`, `fit.json` or `params.json` |
| `/` | Static mount of `ui/` (`index.html`). Registered last so the API routes take priority |

## UI ([ui/index.html](ui/index.html))
- Pick a video and it plays on the **left** straight away from a local object URL. When a run is loaded from the Debug panel, the video comes from the server instead (`/download/<job>/input`).
- **Two language dropdowns**, both filled from `/languages` with no default: "Video language" (spoken language) and "Translate to" (target language). "Upload & Process" stays disabled until a video and both languages are chosen.
- **Voice dropdown:** filled from `/tts-options`, and rebuilt whenever "Translate to" changes. It lists that language's voices as `Name (female/male)`. English has no voices of its own, so it shows the Hindi voices. The default is "Auto (one per speaker)". A picked voice is used for Speaker #1, and other speakers are assigned automatically. The dropdown is disabled until a target language is chosen.
- **Style dropdown:** "Neutral" (the default) or one of the 14 API styles.
- **Three columns:** the video, **Original** subtitles and **Translated** subtitles. On screens narrower than 1000 px they stack.
- "Upload & Process" sends the file and both languages to `/upload`. When it returns, both subtitle columns fill with one row per chunk: `Speaker #k [m:ss.s-m:ss.s]` with the transcript (Original) or the translation (Translated) underneath, colored by speaker.
  - **Original:** a failed chunk shows "(transcription failed)" in grey.
  - **Translated:** a failed chunk shows "(translation failed)", or "(no transcript)" when ASR failed.
  - The error appears as a tooltip.
- **"Now speaking" box:** each subtitle column has one at the top. It follows the video's current time and shows the label plus that column's text in a larger font, like a running subtitle.
- **Syncing:** the matching row is highlighted and scrolled into view in both columns at once. Clicking a row in either column seeks the video to the chunk start.
- **Audio switch** above the video: **Original** / **Translated**. Translated is enabled once processing finishes.
  - **How Translated works:** browsers can't reliably select an audio track inside a video file, so the UI doesn't load `dubbed.mp4` for this. It mutes the video (the local file) and plays `dubbed_audio.wav` in a hidden `<audio>` element kept in sync.
  - **What stays in sync:** play and pause, seeking, playback rate and volume. Any drift over 0.25 s is corrected on each `timeupdate`.
  - **Mute button:** in Translated mode the video's own sound is forced to stay muted, so the video's mute button doesn't silence the dub.
  - Switching back to Original pauses the dub and unmutes the video.
- **Status line:** shows the timings for every stage (including TTS and dubbing), the number of translation requests and the failure counts.
- **Below the video:** download links for `dubbed.mp4` (both audio tracks), `dubbed_audio.wav` and `dubbed_vocals.wav`, the vocals and background players, and links to `diarization.json`, `chunks.json` and `pauses.json`.
- **Debug button** (next to Upload) opens a panel for tuning dub fitting without new API requests:
  - **Run selector + Load run:** lists finished runs (`/debug/jobs`). Loading one:
    - plays the run's own video from the server, so you don't have to pick the file again;
    - fills both subtitle columns;
    - loads the run's dub audio (or the last debug refit's) into the Translated switch;
    - fills the param inputs with the last refit's params, or the defaults.
  - **Param inputs:** one per `FitParams` field, with hover help. Inputs that differ from the default are highlighted. "Reset to defaults" restores them.
  - **Refit:** calls `/debug/refit`, switches the audio to Translated with the new dub, refreshes the subtitles, and shows a summary (global speed, borrowed, padded, cut).
    - **Per-chunk table:** slot, TTS length, trimmed edge silence, needed and applied speed, pauses before → after (count), borrowed − / + seconds, stretch `k`, end pad, cut, gain.
    - **Highlighting:** speeds above 1.4×, pads above 0.5 s, and any cut are highlighted.
    - **Clicking a row** seeks to 0.3 s before that chunk's dub starts.
  - **"also rebuild dubbed.mp4":** also builds a debug `dubbed.mp4`. Download links appear after the refit.

## On-disk layout per job

```
storage/<job_id>/
├── input.mp4          # original upload
├── audio.wav          # extracted 44.1 kHz stereo audio
├── vocals.wav         # Demucs vocals stem
├── bg_noise.wav       # sum of drums + bass + other
├── vocals_16k.wav     # vocals, mono 16 kHz (diarization / ASR input)
├── diarization.json   # cleaned speaker turns
├── pauses.json        # every pause >= 0.5 s in the vocals, with durations
├── chunks.json        # ASR chunks, with transcript text
├── chunks/
│   └── 0000.wav ...   # per-chunk audio sent to the ASR API
├── translation_raw/
│   └── 0001.json ...  # every translation request and its raw response
├── tts/
│   └── 0000.wav ...   # per-chunk speech of the translation, 24 kHz mono (as returned)
├── dub/
│   └── 0000.wav ...   # per-chunk TTS fitted to its slot and gain-matched, 24 kHz mono
├── dubbed_vocals.wav  # all fitted TTS on the video timeline, 44.1 kHz stereo
├── dubbed_audio.wav   # dubbed_vocals + bg_noise, 44.1 kHz stereo
├── dubbed.mp4         # input video + Original and Translated audio tracks
└── debug/             # only after a debug refit; the run's own files above are untouched
    ├── dub/ ...           # fitted clips from the last refit
    ├── dubbed_vocals.wav
    ├── dubbed_audio.wav
    ├── dubbed.mp4         # only when "also rebuild dubbed.mp4" was ticked
    ├── params.json        # FitParams of the last refit
    └── fit.json           # per-chunk fits + stats of the last refit
```

## Current limitations and notes
- Processing is synchronous inside `/upload`, so `/status` only ever shows the final state to clients. The intermediate statuses aren't observable.
- Jobs live only in memory. After a restart `/status` returns 404, but the files remain in `storage/` and `/download` still works.
- Nothing cleans up `storage/`.
- Jobs created before the diarization stage have no `vocals_16k.wav`, `diarization.json` or `chunks.json`.
- If `HF_TOKEN` is missing or the model terms haven't been accepted, `/upload` fails with HTTP 500 after separation has already finished.
- ASR sends the vocals audio to an outside service (Bodhan) and costs money per second of audio. The API's rate limits aren't documented. Requests are sent one at a time because of this, so ASR on a 10-minute video takes roughly 1–2 minutes.
- Very short chunks (under about 1 s) may come back empty or as junk text.
- The silence threshold is computed once for the whole file. A much quieter speaker, or audible Demucs bleed in the vocals stem, can hide real pauses. `SILENCE_DB` hasn't been tuned.
- Batched translation relies on the model keeping the `[i]` markers. If it merges or reorders sentences across markers, the batch is bisected, which costs extra requests. In the worst case that's about one request per chunk.
- Each batch is translated independently, so there's no context carried across batch boundaries (such as a summary, glossary or the previous batch's text). The API takes only the text to translate, so adding context would mean it gets translated and billed too.
- A translation batch can mix speakers. Each line maps back to its own chunk, so subtitles stay per speaker.
- Translation runs after all ASR finishes, and both go one request at a time, so a 10-minute video spends a few minutes in ASR plus translation.
- TTS adds one request per chunk, also one at a time, so it's the slowest API stage. Roughly 40–80 requests for a 10-minute video.
- Voices are assigned by speaker order, not speaker gender.
- **The global speed is set by the hardest chunk.** With `speed_quantile = 1.0`, one long translation in a short slot speeds up the whole video. Lowering the quantile (for example to 0.9) lets the outliers get extra per-chunk speed instead.
  - For reference, the earlier per-chunk strategy's first full run (13 chunks, English → Hindi) had raw TTS a median **1.41×** longer than its slot, with speeds from 0.85× to 1.96×.
  - Speech sounds rushed above about 1.4×.
- Pause stretching can make delivery sound halting in chunks much shorter than their slot, because long pauses absorb most of the extra time. `stretch_power` and `stretch_max_pause` control this.
- Dubbed speech is aligned per chunk, not per word, so lip sync within a chunk isn't attempted.
- Speech outside chunks isn't dubbed. That includes segments dropped as too short (under 0.3 s) or as interjections, and chunks whose ASR, translation or TTS failed. Those regions have background only.
- `bg_noise.wav` is Demucs's estimate, so faint traces of the original voice can remain under the dub.
- `dubbed.mp4` copies the input's video stream into an MP4. Inputs with codecs MP4 can't hold may fail at this step.

## Planned (not implemented)
[ideas.md](ideas.md) describes the next stages. Per-chunk translation is now done (stage 7). Still planned:
- translation units that let one output sentence span several chunks, with time slots from the first to the last chunk;
- passing context (summary, glossary, previous unit) between units;
- finer timing than one slot per chunk, for example word-level alignment or lip sync.
