# Implementation Plan: Short UI Segments with Sentence-Chunked Translation & Merged TTS

## Goal
Keep the **short ASR segments (`sub_chunks`, ~3–14.7s)** in the user-facing Studio UI (with Gemini punctuation/disfluency edits applied), while internally keeping the **merged speaker turns (`gap < 0.8s`, same speaker)** for translation, LLM review, TTS, and dubbing.

When a short UI segment does not end in sentence punctuation (mid-sentence cutoff from ASR chunking), display its mapped translation slice followed by a **slightly dimmed continuation preview** up to **`min(next_punctuation, 50 chars)`** from the following segment(s). Also remove the per-segment TTS play (`▶`) button from the segment rows.

---

## 1. Backend Changes

### 1.1 `backend/asr.py` — Punctuate Short Segments Before Merging
Currently, `studio.py` and `main.py` call `asr.merge_chunks(chunks)` *before* `asr.punctuate_chunks(...)`, so `sub_chunks` only have raw unpunctuated ASR text while only the giant merged chunk gets Gemini cleanup.

- **Change the order & prompt:**
  1. Run `asr.punctuate_chunks(jdir, chunks, language, progress=report)` **on the short ASR chunks first** (in windows of `PUNCT_WINDOW = 25`).
  2. Update `PUNCT_PROMPT` in `backend/asr.py` so Gemini knows consecutive items with the same `speaker` are parts of a continuous turn split at short pauses:
     - If a sentence continues into the next same-speaker item, **do NOT place a period/danda at the end of the first item**; let the sentence flow naturally into the next item.
     - Still add internal sentence/clause punctuation, fix contractions, and remove fillers/stutters.
  3. Call `asr.merge_chunks(chunks)` **after** `punctuate_chunks`:
     - Each parent merged chunk (`gap < 0.8s`, same speaker) gets:
       - `text`: `" ".join(s["text"] for s in sub_chunks)`
       - `text_raw`: `" ".join(s.get("text_raw", s["text"]) for s in sub_chunks)`
       - `punctuated`: `any(s.get("punctuated") for s in sub_chunks)`
       - `sub_chunks`: list of the short segments `{id, speaker, start, end, cut_start, cut_end, text, text_raw, punctuated, error}`.

---

### 1.2 `backend/translate.py` — Sentence-Anchored Mapping & `+50 chars / Next Punctuation` Overflow
Translation continues to run on the **merged chunks** (`chunks`), where `translate_chunks` splits any merged chunk `> 700` chars at sentence punctuation and translates in batches.

Add a helper `map_sub_translations(chunks: list[dict])` called whenever a merged chunk gets or updates its `translation` (after translation, after LLM review, or after user edits):

1. **Single-Sub-Chunk Fast Path:**
   - If `len(chunk["sub_chunks"]) == 1`:
     - `sub["translation"] = chunk["translation"]`
     - `sub["translation_overflow"] = None`

2. **Multi-Sub-Chunk Sentence-Anchored Split:**
   - Given a merged `chunk` with `sub_chunks = [s_0, s_1, ..., s_{m-1}]`:
   - Concatenate `s_k["text"]` with spaces to record each `s_k`'s exact character interval `[src_a, src_b]` in `chunk["text"]`.
   - Split `chunk["text"]` into source sentences (at `SENTENCE_END = set("।॥.?!۔؟᱾᱿꯫…")`, ignoring inner dots like `3.5` or initials) and `chunk["translation"]` into target sentences.
   - Pair source and target sentences (1-to-1 when counts match; or group proportionally at sentence boundaries so alignment **resets at sentence boundaries** and never accumulates drift over a 40s turn).
   - Map each `sub_chunk`'s source boundary `src_b` to a target character boundary `tgt_b` in `chunk["translation"]`:
     - If `src_b` lands at the end of a source sentence, snap `tgt_b` to the exact end of the corresponding target sentence.
     - If `src_b` lands inside a source sentence (mid-sentence cutoff, `fraction = (src_b - sent_src_a) / (sent_src_b - sent_src_a)`), place `tgt_b` at the same character fraction inside the corresponding target sentence, **snapped to the nearest word boundary (space)**.
   - Assign each `sub_chunk`'s non-overlapping slice:
     - `s_k["translation"] = chunk["translation"][tgt_a:tgt_b].strip()`

3. **Computing `translation_overflow` (`min(next_punct, 50 chars)`):**
   - Check whether `s_k["text"].rstrip()` ends with a sentence-ending punctuation mark (`SENTENCE_END`, optionally followed by closing quotes/brackets `CLOSERS`).
   - If it **does** end in sentence punctuation (or is the last sub-chunk of the merged chunk):
     - `s_k["translation_overflow"] = None`
   - If it **does NOT** end in sentence punctuation:
     - Look at the remaining translated text in the merged chunk after `tgt_b`: `rem = chunk["translation"][tgt_b:].lstrip()`.
     - Find the first punctuation mark in `rem` belonging to `SENTENCE_END | CLAUSE` (`।॥.?!۔,;:،؛—–`, ignoring inner dots), including any trailing `CLOSERS`.
     - If a punctuation mark is found at index `p_end <= 50`:
       - `overflow = rem[:p_end].strip()`
     - Otherwise (next punctuation is `> 50` chars away or none exists):
       - Cut `rem[:50]` at the last word boundary (space) `<= 50` chars (and append `…` if `len(rem) > 50`).
     - Store `s_k["translation_overflow"] = overflow or None`.

---

### 1.3 `backend/studio.py` — Expose Short `sub_chunks` to the UI & Handle Edits / Review / Refresh
1. **`_segments(chunks)` Snapshot:**
   - Flatten `chunk["sub_chunks"]` (falling back to `[chunk]` for legacy/unmerged runs) so `record["segments"]` returns the **16 short UI segments** instead of the 5 giant merged chunks.
   - Each UI segment dict includes:
     - `id`: `sub["id"]` (the original 0..N-1 ASR segment id)
     - `parent_id`: `chunk["id"]` (the merged unit id)
     - `speaker`, `start`, `end` (from `sub`)
     - `text`: `sub.get("text")`
     - `error`: `sub.get("error") or chunk.get("error")`
     - `translation`: `sub.get("translation")`
     - `translation_overflow`: `sub.get("translation_overflow")`
     - `translation_error`: `chunk.get("translation_error")`
     - `translation_original`: `sub.get("translation_original")`
     - `review`: `sub.get("review")` (or parent `chunk.get("review")` mapped to the sub-chunk)
     - `review_error`: `chunk.get("review_error")`
     - `tts`, `tts_voice`, `tts_duration`, `tts_error`, `dub`, `dub_error`: inherited from the parent merged `chunk` (with `slot` / speed display reflecting the merged unit).
     - `text_edited`, `translation_edited`, `retranslate`, `refresh`.

2. **Progress Counters (`_asr_done`, `_translate_done`, `_review_done`, `_tts_done`):**
   - Keep UI segment counts consistent so progress bars (`X / Y segments`) match the number of UI segments (or report clearly).

3. **Editing a Short UI Segment (`PUT /v2/runs/{run_id}/segments/{seg_id}/text` & `/translation`):**
   - Look up the sub-chunk `sub` with `sub["id"] == seg_id` and its parent merged `chunk`.
   - **Transcript edit (`edit_text`):**
     - Update `sub["text"] = text`, `sub["text_edited"] = True`.
     - Rebuild parent `chunk["text"] = " ".join(s["text"] for s in chunk["sub_chunks"] if s.get("text"))`.
     - Mark `sub["retranslate"] = sub["refresh"] = True` and parent `chunk["retranslate"] = chunk["refresh"] = True`.
   - **Translation edit (`edit_translation`):**
     - Update `sub["translation"] = text`, `sub["translation_edited"] = True`.
     - Rebuild parent `chunk["translation"] = " ".join(s["translation"] for s in chunk["sub_chunks"] if s.get("translation"))` via `review.set_translation(chunk, joined_tr)`.
     - Recompute `translation_overflow` for the sibling `sub_chunks` in `chunk` (since `sub`'s translation changed, the previous sub-chunk's dimmed `+50 chars` preview updates automatically!).
     - If `info["stage"] == "dubbed"`, mark `sub["refresh"] = True` and `chunk["refresh"] = True`.

4. **Refreshing an Edited Segment (`POST /v2/runs/{run_id}/segments/{seg_id}/refresh`):**
   - Find the parent merged `chunk` containing `seg_id`.
   - If `chunk.get("retranslate")`:
     - Re-translate the parent merged `chunk`, then re-run `map_sub_translations([chunk])` (preserving any sibling `sub_chunk` where `translation_edited` is `True`).
   - If `info["stage"] == "dubbed"`:
     - Re-synthesize TTS for `only={chunk["id"]}` (`tts.synthesize_chunks` unchanged!).
     - Call `dubbing.refit_segments(jdir, chunks, {chunk["id"]}, ...)` (unchanged!).
     - If lip-synced, update lip-sync over `fit["span"]` (unchanged!).
   - Clear `refresh` and `retranslate` flags on `chunk` and its `sub_chunks`.

5. **Review Stage (`backend/review.py` & `choose_translation`):**
   - `review.review_chunks` continues to check the merged `chunks` (where `slot_s` and `max_chars` match the actual TTS/dubbing unit).
   - When `review.review_chunks` modifies `chunk["translation"]`, call `map_sub_translations([chunk])` for both `translation_original` and the reviewed `translation` so each `sub_chunk` has `sub["translation_original"]`, `sub["translation"]`, `sub["translation_overflow"]`, and `sub["review"]`.
   - Clicking **Revert / Use edit** (`POST /v2/runs/{run_id}/segments/{seg_id}/translation`) toggles the parent merged `chunk` between `translation_original` and `review["reviewed"]` and re-maps its `sub_chunks`.

---

## 2. Frontend Changes (`ui/index.html`)

### 2.1 Render Dimmed `translation_overflow`
In `fillTranslation(row, s, state)` (`ui/index.html` around line 2356):
- Render `s.translation` as the primary text node.
- If `s.translation_overflow` is present:
  - Append a `<span class="seg-tr-overflow">` containing `' ' + s.translation_overflow`.
  - Style `.seg-tr-overflow` in CSS with `opacity: 0.5; user-select: none;` (slightly dimmed, clearly distinguishable as lookahead context from the next segment).
- Include `s.translation_overflow` in `row.dataset.trKey` so the row re-renders whenever overflow changes.
- In `startEdit(row, 'translation')`, `area.value` continues to use `s.translation` only (never including `s.translation_overflow`), so editing never duplicates text.

### 2.2 Remove the Per-Segment Play (`▶`) Button
In `fillDub(row, s, rec, state)` (`ui/index.html` around lines 2604–2645):
- Remove the creation and insertion of the `<button class="play">▶</button>` element (and unused `clipAudio` / `paintClipButtons` helpers if no longer referenced elsewhere).
- Keep the voice name (`s.tts_voice`) and speed badge (`1.32×`) on the segment row.

---

## 3. Verification Plan
1. **Existing Run Migration / Compatibility:**
   - Verify that loading the last run (`7c93f386839d4b14985eec64e342fc7d`) or re-mapping its `chunks.json` displays all **16 short segments** in the UI instead of the 5 giant blocks.
2. **Mid-Sentence Overflow Check:**
   - Verify that segments ending without sentence punctuation (such as raw segment `1`, `3`, `4`, `5`, `8`, `9`, `10`, `12`, `13`, `14` in `7c93f386839d4b14985eec64e342fc7d`) show their Hindi translation slice followed by a dimmed continuation stopping at `min(next_punctuation, 50 chars)`.
   - Verify that segments ending with `.`, `?`, `!`, or `।` have `translation_overflow = null`.
3. **Editing & Refresh Check:**
   - Edit a short segment's translation in the UI, verify the parent merged translation and the previous segment's dimmed overflow update cleanly, and verify TTS/dubbing still runs on the merged `< 0.8s` unit without change.
   - Verify the per-segment `▶` play button is removed from all segment cards.
