# Video Dubbing Studio Pipeline (`pipeline.md`)

End-to-end architecture for the Studio (`/v2`) video dubbing and lip-sync pipeline.

---

## 1. Overview & Two-Tier Segment Model

To keep the editor ergonomic while giving translation, TTS, and dubbing full multi-sentence context, the pipeline uses a **two-tier segment representation**:

1. **UI Segments (`sub_chunks`, ~3–14.7s each):**
   - Created during diarization/pause-chunking and shown in the Studio editor.
   - Hold the short, timestamped source text (after Gemini punctuation & disfluency cleanup) and the corresponding mapped slice of the translation (`translation`), plus a dimmed lookahead continuation (`translation_overflow`, up to `min(next_punctuation, 50 chars)`) whenever the source segment cuts off mid-sentence.
2. **Internal Merged Units (`chunks`, same-speaker gap `< 0.8s`):**
   - Consecutive same-speaker UI segments separated by `< 0.8s` are grouped into parent merged units in `chunks.json`.
   - Translation (`translate.py`), LLM review (`review.py`), TTS (`tts.py`), and Dubbing (`dubbing.py`) operate on the merged units so sentences are never translated or synthesized as broken halves.

---

## 2. Stage-by-Stage Pipeline

### Stage 1: Video Ingestion, Separation, Diarization & Chunking (`POST /v2/runs`)
- **Input:** Uploaded video file or YouTube fetch (`backend/youtube.py`, capped at 720p / 60 min, trimmed if a time range is selected).
- **Audio Extraction (`backend/main.py`):** Extracts stereo 44.1 kHz `audio.wav`.
- **Vocal Separation (`backend/main.py`):**
  - Model: **Mel-Band RoFormer** (`melband-roformer-kim-vocals`), batched overlap-add in `bf16`/`fp16` with FlashAttention SDPA.
  - Produces `vocals.wav` (isolated speech) and `bg_noise.wav` (`audio.wav - vocals.wav`).
- **Speaker Diarization (`backend/diarization.py`):**
  - Downsamples `vocals.wav` to 16 kHz mono `vocals_16k.wav`.
  - Runs **NVIDIA Nemotron-3-Diarization** (`nvidia/Nemotron-3-Diarization`), flattens overlaps at midpoints, drops silent bleed (`< 20%` voiced frames above `-30 dB` relative to 95th percentile), drops segments `< 0.3s`, and absorbs `< 0.5s` sandwiched interjections.
- **Face & Active Speaker Refinement (`lipsync/faces.py`):**
  - Detects shots (PySceneDetect), face tracks (InsightFace `buffalo_l` SCRFD + ArcFace embeddings at 25 fps), and active speaker scores (**Light-ASD**).
  - Splits, merges, or relabels audio speaker turns where on-screen speaking faces clearly vote (`>= 2.5s` clear speech). Saves `faces.json` for reuse during lip-sync.
- **Speaker Gender Classification (`backend/gender.py`):**
  - Runs `audeering/wav2vec2-large-robust-24-ft-age-gender` on up to 30s of each speaker's longest turns (`>= 3.0s` speech and `>= 0.65` confidence required, else `"unknown"`).
- **ASR Chunking (`diarization.make_chunks`):**
  - Merges same-speaker turns closer than `LONG_PAUSE = 2.5s`, then recursively splits any run longer than `MAX_CHUNK = 14.7s` (`15.0s` minus `2 * 0.15s` pad) at the longest pause (`>= 0.27s`) in the middle `6.0s` window (or lowest sustained energy point).
  - Stops at status `diarized`.

---

### Stage 2: ASR, Gemini Punctuation & Internal Merging (`POST /v2/runs/{run_id}/transcribe`)
- **Speech-to-Text (`backend/asr.py`):**
  - Cuts `chunks/<id>.wav` from `vocals_16k.wav` using `[cut_start, cut_end]` and sends each short chunk to Bodhan ASR (`indic-transcribe`).
  - Rejects junk transcripts (`asr._junk_reason`): a 1–10 char unit repeated 10+ times in a row, or under 80% of letters in the language's script (Latin always allowed, for code-mixing). Junk is retried like a 5xx; if every retry is junk, the chunk is marked failed (`text=None`, `error`), so translation skips it and an ASR retry resends it.
  - Publishes each short segment to the UI as soon as its transcript arrives. Saves raw transcripts in `chunks_asr_raw.json`.
- **Gemini Punctuation & Disfluency Cleanup (`asr.punctuate_chunks`):**
  - Sends the short ASR segments in windows of 25 (`PUNCT_WINDOW = 25`) to `google/gemini-3.5-flash-lite` on OpenRouter.
  - Restores sentence and clause punctuation across consecutive same-speaker segments (without adding false periods when a sentence continues into the next segment), fixes broken contractions, and strips verbal fillers (`"uh"`, `"um"`, stutters, and lecturer tag `"right"`).
- **Internal Turn Merging (`asr.merge_chunks`):**
  - Groups consecutive same-speaker segments with gap `< 0.8s` (`MERGE_MAX_GAP = 0.8`) into parent chunks in `chunks.json`, keeping the short punctuated segments in `chunk["sub_chunks"]`.

---

### Stage 3: Machine Translation & Sub-Segment Mapping (`POST /v2/runs/{run_id}/translate`)
- **Sentence-Chunked Translation (`backend/translate.py`):**
  - Translates each merged chunk via Bodhan `indic-translate` (`target_script="codemix"` for Indic languages).
  - Merged chunks longer than `MAX_BATCH_CHARS = 700` are split at sentence-ending punctuation (`।॥.?!۔`), then clause marks, then spaces.
  - Packs up to `700` chars / `30` pieces per request using `[1] ... [n]` markers, throttled to `15` requests per `61s`.
- **Mapping Translations to UI Sub-Segments:**
  - Aligns source sentences and translated sentences inside each merged chunk so alignment resets at every sentence boundary.
  - Splits sentences that span across multiple `sub_chunks` proportionally by source character share (snapped to word boundaries) into `sub["translation"]`.
  - When a `sub_chunk`'s source `text` does not end in sentence punctuation, populates `sub["translation_overflow"]` with the following translated text up to **`min(next_punctuation, 50 chars)`** (snapped to a word boundary), displayed slightly dimmed in the UI.

---

### Stage 4: LLM Translation Check (`POST /v2/runs/{run_id}/review`)
- **Automated Review (`backend/review.py`):**
  - Sends windows of 25 segments (`CONTEXT = 2` read-only neighbors on each side) to `google/gemini-3.5-flash-lite` on OpenRouter with speaker gender, slot duration, `chars`, and `max_chars` (`slot_s * 1.4 * 14.0`).
  - Flags and rewrites `too_long`, `untranslated`, `mistranslation`, `too_literal`, `broken_meaning`, `punctuation`, and `wrong_gender`.
  - Re-maps reviewed translations back onto `sub_chunks` and preserves `translation_original` so edits can be reverted in the UI.

---

### Stage 5: TTS & Speed-Fitted Dubbing (`POST /v2/runs/{run_id}/dub`)
- **Voice Assignment (`backend/tts.py`):**
  - Suggests gender-matched native voices per speaker (or user overrides) and optional speaking style (`news`, `educational lecture`, etc.).
- **Speech Synthesis (`tts.synthesize_chunks`):**
  - Synthesizes each merged chunk's translation into `tts/<id>.wav` via Bodhan `indic-speak`.
  - Texts longer than `MAX_TTS_CHARS = 200` are greedily split at sentence marks (`>= 40` chars in), clause marks, or word spaces, synthesized separately, trimmed of leading/trailing silence (`-35 dB`, keeping `20 ms` pad), and joined with `180 ms` pause (sentence), `90 ms` pause (clause), or `10 ms` crossfade (word).
- **Speed-Up & Cadence Dubbing (`backend/dubbing.py`):**
  - Matches each TTS clip's loudness to the original speaker in `vocals_16k.wav` (clamped to `0.25x–4.0x`).
  - Supports `vanilla`, `merged`, `banded`, `banded_fine`, `cadence`, and `cadence-fine` (the default) strategies (capped at `MAX_SPEED = 1.58x`, never slowed down `< 1.0x`).
  - **`cadence` strategy:** Trims TTS edge silence, shrinks unmatched TTS pauses (`> 0.25s` down to `0.15s`) when speed-up is needed, pairs internal TTS pauses with original speaker pauses by speech progress (`±12%`), enforces even speed bands (`fastest - 0.35x`, neighbor step `<= 0.2x`), and stretches matched pauses so vocal onsets lock to the original speaker.
  - **`cadence-fine` strategy (default):** `cadence` plus a progress window that tightens on long units (`τ(T) = min(12%, 12%·√(8 s / T), 2 s / T)` for `T` s of voiced speech, capping drift at `±2.0 s`) and a separate `atempo` speed per stretch between aligned pauses (`≥ 1.0x`, within `0.85–1.20×` of the unit's speed, neighbouring stretches within `0.15x`), with the block cut in the middle of the anchor pauses.
  - Mixes the 44.1 kHz stereo dub track with `bg_noise.wav` plus non-segment vocal reactions/laughter (`GAP_GAIN = 1.0` outside `cut_start..cut_end ± 50 ms`), writing `dubbed_vocals.wav`, `dubbed_audio.wav`, and dual-track `dubbed.mp4`.

---

### Stage 6: Lip-Sync (`POST /v2/runs/{run_id}/lipsync`)
- **Pre-Pass (`lipsync/prepass.py`):**
  - Reuses `faces.json` and maps dubbed speaking intervals to on-screen face tracks (`plan.json`).
- **LatentSync Worker & SyncNet Gate (`lipsync/worker.py`, `lipsync/syncscore.py`):**
  - Crops speaking face regions at 25 fps (`FACE_TARGET = 220 px`, clamped `256–768 px`) and runs **LatentSync 1.5** (`10` steps, guidance `1.5`, DeepCache).
  - Scores each synced clip with **SyncNet**: keeps the clip only if confidence `>= 3.0` (`KEEP_MIN`) and beats the unsynced crop by `>= 1.5` (`KEEP_GAIN`).
  - Composites kept clips back into `dubbed.mp4` to produce `lipsynced.mp4`.
