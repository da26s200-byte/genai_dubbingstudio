# ASR chunking strategy

How diarized speaker turns are cut into chunks for ASR. The ASR model can't take audio of 25 s or longer, so every chunk must stay under that.

- Code: [backend/diarization.py](backend/diarization.py) (`build_chunks` and helpers)
- Pipeline context: [pipeline_final.md](pipeline_final.md#pauses-and-asr-chunking)

_Last updated: 2026-10-21 (v4: global split into the fewest chunks, runs break at 4 s gaps)_

---

## Shared by both strategies

### Input: cleaned diarization turns
Produced by `diarize_vocals` before chunking:
1. **Flatten** diarizer output to one speaker per moment. A partial overlap is cut at its midpoint, and a segment fully inside the previous one is dropped.
2. **Drop silent turns:** a segment with fewer than 20 % (`MIN_VOICED`) of its frames above the silence threshold is dropped. These are bleed in the vocals stem that the diarizer's level normalisation can make look like speech. Added 2026-10-21.
3. **Clean:**
   - drop segments shorter than 0.3 s (`MIN_SEG`);
   - drop a segment shorter than 0.5 s (`INTERJECTION`) when both neighbours belong to the same other speaker. It is treated as a pause in that speaker's turn.
4. **Relabel** speakers as 1..n in order of first appearance.

### Hard limits
- v1 and v2: `HARD` = 24 s, the cap on the audio sent to ASR, padding included. This leaves a 1 s margin under the 25 s limit. The speech span is capped at `MAX_SPAN = HARD - 2*PAD` = 23.7 s.
- v3: `MAX_CHUNK` = 18 s of speech span (18.3 s with padding). The hosted Bodhan API itself accepts up to 30 s.
- v4: `MAX_CHUNK` = 19.7 s of speech span (`MAX_AUDIO` = 20 s with padding).
- `PAD` = 0.15 s on each side in all versions.

### Run boundaries
A speaker change, or a same-speaker gap of at least `LONG_PAUSE`, always ends a chunk: 2 s in v1–v3, 4 s in v4.

### Padding (applied last)
- Each chunk gets `cut_start = start - PAD` and `cut_end = end + PAD`.
- The padding is limited to the midpoint of the gap to the neighbouring chunk, whatever its speaker.
- It is clamped to `[0, audio duration]`.

`start` / `end` are the speech span, used for display and timing. `cut_start` / `cut_end` are what to cut from `vocals_16k.wav` for ASR.

---

## Current strategy: global split into the fewest chunks (v4)

### Idea
v3 walked forward greedily and cut at the last pause of 1 s or more in the window, or else at the longest shorter pause, wherever it was. When the only good pause was early in the window, the chunk came out short, and nothing checked whether that cost an extra chunk later. Together with the 2 s run break, a 61 s single-speaker clip came out as 1.7, 5.1, 5.4, 5.3, 14.5 and 11.9 s (6 requests).

v4 picks all cuts of a run at once: the **fewest chunks** that fit `MAX_CHUNK`, and among those, the split whose cuts have the **most pause time**. It also breaks runs only at same-speaker gaps of 4 s or more, so speech separated by 2–4 s can share a chunk.

### Constants
| Constant | Value | Meaning |
|---|---|---|
| `LONG_PAUSE` | 4.0 s | A same-speaker gap between diarization turns at least this long ends a run. Shorter gaps can end up inside a chunk, and the silence is billed |
| `MAX_CHUNK` | 19.7 s | `MAX_AUDIO − 2 × PAD`. Runs longer than this are split. No chunk's speech span exceeds it |
| `MIN_PAUSE` | 0.5 s | Silent stretches at least this long are recorded as pauses, and are cut options |
| `SILENCE_DB` | -30 dB | Frames this far below the **whole file's** 95th-percentile level are silent |
| `SUSTAIN` | 0.2 s | Averaging window for the no-pause fallback |
| `FALLBACK_WINDOW` | 6 s | The no-pause fallback searches the last this-many seconds before the `MAX_CHUNK` limit |

`CUT_PAUSE` and `MIN_HEAD` from v3 are gone.

### Algorithm
1. **Pauses (`find_pauses`):** the same as v3.
2. **Runs:** as before, with `LONG_PAUSE` = 4 s.
3. **Fit check:** a run of `MAX_CHUNK` or less is one chunk.
4. **Cut options (`_cut_options`):** every pause lying inside the run, weighted by its length (chunk ends at the pause start, the next starts at its end). Wherever speech goes on for more than `MAX_CHUNK` with no pause, quiet-point cuts (lowest `SUSTAIN`-averaged energy in the last `FALLBACK_WINDOW` before the limit, weight 0) are added, so a valid split always exists.
5. **Shortest path (`_split`):** nodes are the run start, the cut options and the run end. An edge is a chunk from one node's start to a later node's end, allowed if it's at most `MAX_CHUNK` long. The path minimises `(number of chunks, −total weight of the cuts)`. O(n × the options within one `MAX_CHUNK` window).

### Example
The run from the 61 s clip above, 13.75–61.09 s (47.3 s, one speaker). Its pauses: 1.48 s at 15.7, 1.96 s at 19.3, 0.52 s at 25.3, 1.18 s at 26.7, 0.66 s at 33.2, 0.52 s at 44.2, 0.78 s at 48.4.

- 47.3 s needs at least 3 chunks. The 3-chunk splits are: cuts at 26.7 + 44.2 (1.70 s of pause), 33.2 + 48.4 (1.44 s) and 25.3 + 44.2 (1.04 s).
- The first wins: chunks of 12.9, 16.3 and 16.4 s. Together with the isolated 1.7 s turn at the start, the clip is 4 requests instead of 6.

### Known limitations / open points
- **One threshold for the whole file:** as in v3.
- **Weight is pause length only:** a split doesn't prefer balanced chunk lengths beyond what the fewest-chunks rule gives.
- **Billed silence:** gaps under 4 s can be sent inside a chunk.
- **Short runs** still become their own chunks.

---

## Previous strategy: greedy cut at the last long pause, 18 s cap (v3, replaced)

### Idea
The hosted ASR API is rate-limited and each chunk is one request, so chunks should be as long as possible. Leave a speaker's run alone unless it's over 18 s. If it is longer, walk forward greedily: end each chunk at the **last** pause of 1 s or more within 18 s of the chunk start.

Pauses are detected once over the whole file and saved to `pauses.json`, so they're documented for later stages (translation units, dubbing timing).

### Constants
| Constant | Value | Meaning |
|---|---|---|
| `LONG_PAUSE` | 2.0 s | A same-speaker gap between pyannote turns at least this long ends a run |
| `MAX_CHUNK` | 18 s | Runs longer than this are split. No chunk's speech span exceeds it |
| `CUT_PAUSE` | 1.0 s | Preferred cut: the last pause at least this long |
| `MIN_PAUSE` | 0.5 s | Silent stretches at least this long are recorded as pauses |
| `MIN_HEAD` | 1.0 s | A chunk never ends less than this far after its start |
| `SILENCE_DB` | -30 dB | Frames this far below the **whole file's** 95th-percentile level are silent |
| `SUSTAIN` | 0.2 s | Averaging window for the no-pause fallback |
| `FALLBACK_WINDOW` | 6 s | The no-pause fallback searches 12–18 s after the chunk start |

### Algorithm
1. **Pauses (`find_pauses`):** compute one silence threshold for the whole envelope. Every stretch of silent frames lasting at least `MIN_PAUSE` is a pause. Write them all to `pauses.json` with start, end and duration.
2. **Runs:** the same as v2.
3. **Fit check:** a run of `MAX_CHUNK` or less is one chunk, sent to ASR as is.
4. **Greedy split (`_split` / `_cut_point`):** while the remaining run is longer than `MAX_CHUNK`:
   - **Candidates:** pauses starting between `start + MIN_HEAD` and `start + MAX_CHUNK`, and ending before the run ends.
   - Take the **last** candidate of at least `CUT_PAUSE`.
   - If none is that long, take the longest candidate (latest on ties).
   - If there are no candidates, cut at the lowest `SUSTAIN`-averaged energy in the last `FALLBACK_WINDOW` before the limit.
   - The chunk ends at the pause start, and the next chunk begins at the pause end.

### Example
A single-speaker run from 0 to 50 s, with pauses of 1.2 s at 6 s, 0.6 s at 14 s, 1.4 s at 16.5 s, 1.1 s at 31 s and 2.0 s at 40 s (the last two are within pyannote turns, so they don't break the run):

1. **Window 0–18 s:** the pauses of 1 s or more are at 6 s and 16.5 s, so take the last one, at 16.5 s. That gives chunk 1 = 0–16.5 s, and the next chunk starts at 17.9 s.
2. **Window 17.9–35.9 s:** the only pause of 1 s or more is at 31 s. That gives chunk 2 = 17.9–31 s, and the next chunk starts at 32.1 s.
3. **Remaining 32.1–50 s** is 17.9 s, which fits, so it becomes chunk 3.

The result is 3 chunks of 16.5, 13.1 and 17.9 s, so 3 API requests.

### Why it replaced v2
- **Rate limits:** a run of up to 18 s stays whole, and cuts are as late as possible, so long monologues produce the fewest chunks, and so the fewest API requests.
- **Clearer cut rule:** "the last pause of 1 s or more" ends chunks at natural sentence or idea boundaries without needing a recursive search.
- **Pauses are documented:** the whole-file pause list is reusable for translation units and dubbing timing.

### Known limitations / open points
- **One threshold for the whole file:** a much quieter speaker, or Demucs bleed, can hide pauses. v2 used a per-piece threshold.
- **Greedy, not global:** a slightly earlier pause that would give a more natural split is ignored in favour of the latest one of 1 s or more.
- **Pause near the start:** if the only pause of 1 s or more is near the start (after `MIN_HEAD`), the chunk is short. That costs one extra request but still lands on a real pause.
- **Short runs** still become their own chunks, as in v1 and v2.

---

## Previous strategy: recursive energy-based split (v2, replaced)

### Idea
Leave every run alone unless it is too long. Cut a long run once at its best pause, then treat each half the same way, until everything fits.

### Constants
| Constant | Value | Meaning |
|---|---|---|
| `LONG_PAUSE` | 2.0 s | A same-speaker gap at least this long ends a run |
| `MAX_SPAN` | 23.7 s | Runs longer than this get split |
| `MIN_SIDE` | 2.5 s | A silence is only a cut candidate if both sides are at least this long |
| `SILENCE_DB` | -30 dB | Frames this far below the piece's 95th-percentile level count as silence |
| `MIN_SILENCE` | 0.15 s | Quiet stretches shorter than this are ignored |
| `SUSTAIN` | 0.2 s | Averaging window for the fallback cut |

**Energy envelope:** the RMS of `vocals_16k.wav` in 20 ms frames, smoothed over 100 ms.

### Algorithm
1. **Runs.** Join consecutive same-speaker turns into one span (first start to last end, gaps included). A speaker change or a gap of at least `LONG_PAUSE` starts a new run.
2. **Fit check.** A run whose span is at most `MAX_SPAN` becomes one chunk.
3. **Recursive split (`_split`).** Otherwise call `_find_cut` to cut the run in two, then run `_split` on each half.
4. **`_find_cut`:**
   - **Silence cut.** Mark every frame below `p95 × 10^(SILENCE_DB/20)` as silent. These thresholds are computed per piece.
     - Collect every stretch of consecutive silent frames.
     - Discard stretches shorter than `MIN_SILENCE` or with less than `MIN_SIDE` of audio on either side.
     - Pick the **longest** stretch. On ties, pick the one nearest the middle of the piece.
     - The head ends where the silence starts and the tail starts where it ends.
   - **Fallback** when there's no such silence: cut at the frame with the lowest `SUSTAIN`-averaged energy in the middle half (25–75%) of the piece.

### Example
A single-speaker run from 0 to 50 s, with silences of 0.4 s at 9 s, 1.1 s at 23 s and 0.7 s at 38 s:

1. 50 s is over 23.7 s. The longest silence is the 1.1 s one at 23 s. That gives pieces of about 0–23 s and 24.1–50 s.
2. 0–23 s fits, so it's done.
3. 24.1–50 s is 25.9 s, so it's split again. The 0.7 s silence at 38 s wins, giving 24.1–38 and 38.7–50. Both fit.

The result is 3 chunks of about 23, 14 and 11 s.

### Why it replaced v1
- **Global choice.** The cut uses the best pause in the *whole* run. v1 only saw the segments added so far.
- **Finds hidden pauses.** Pauses come from the audio itself. Pyannote often merges short pauses into one segment, so v1 could not see them.
- **Simpler.** It's one recursive function with one fallback, instead of a soft trigger, a hard trigger and four tiers.
- **Fewer cuts.** Runs up to 23.7 s are never cut. v1 started cutting at 20 s.

### Edge cases and how they're handled
| Case | Handling |
|---|---|
| The largest pause is near one end, which would give a tiny fragment | `MIN_SIDE`: pauses with less than 2.5 s on either side aren't candidates |
| A long uninterrupted segment with no silence | Fallback to the lowest sustained energy in the middle half, which keeps the halves balanced |
| The quietest single frame is inside a word (unvoiced consonant, trailing syllable) | The fallback averages over 200 ms, and silence detection needs at least 150 ms |
| Pauses inside one pyannote segment | Found, because pauses come from the energy envelope, not diarization gaps |
| Termination | Every cut falls strictly inside the piece, so the pieces always shrink |
| Padding pushing a chunk over the cap | The fit check uses `MAX_SPAN` = cap minus both paddings |

### Known limitations / open points
- **Threshold is a guess.** `SILENCE_DB = -30` hasn't been tuned. Demucs bleed in the vocals stem raises the noise floor, so fewer frames count as silence and more cuts go through the fallback.
- **Short chunks remain.** A 0.6 s turn by another speaker still becomes its own chunk. Neither strategy merges or skips these.
- **Uneven halves.** After a single cut, a 24.5 s run can become something like 3 s + 21 s. The cut is driven by pause quality, not balance.
- **Silence is spread across chunks.** A run includes its internal gaps under 2 s, so chunks can contain up to about 2 s of silence in places.

---

## Previous strategy: greedy accumulation with a soft target (v1, replaced)

### Idea
Walk through each run, adding segments to the current chunk. When the chunk passes a soft target, cut at the largest pause seen so far, keep the remainder, and continue.

### Constants
| Constant | Value | Meaning |
|---|---|---|
| `PAUSE` | 0.5 s | A same-speaker diarization gap at least this long is a cut candidate |
| `LONG_PAUSE` | 2.0 s | A same-speaker gap at least this long ends a run |
| `SOFT` | 20 s | Past this span, try to cut |
| `MAX_SPAN` | 23.7 s | Past this span, a cut is forced |
| `MIN_SIDE` | 2.5 s | Preferred minimum on each side of a cut |

### Algorithm
1. **Runs:** the same as v2, but a run was kept as a list of diarization segments with their gaps.
2. **Accumulate:** add segments to `cur` one at a time. After each one, while the span of `cur` is over `SOFT`:
   - Call `_find_cut`. If it returns nothing, keep accumulating.
   - If it returns a cut, the head is a finished chunk and the tail becomes the new `cur`, which is re-checked.
3. **`_find_cut`:** the gaps were **diarization gaps between segments**, not audio energy. The tiers:

   | Tier | When | Rule |
   |---|---|---|
   | A | Always | Largest gap of at least `PAUSE` with both sides at least `MIN_SIDE` |
   | B | Span > `MAX_SPAN`, A found nothing | Largest gap of at least `PAUSE`, ignoring `MIN_SIDE` |
   | C | Same | Largest gap of any size |
   | D | Same, single uninterrupted segment | Quietest smoothed-RMS frame 12–23.7 s into it, latest on ties |

### Why it was replaced
- **20 s triggered cuts but wasn't a target.** Once past 20 s, the cut went at the largest valid gap *anywhere* in the chunk. A big pause 4 s in produced a 4 s chunk. Chunk lengths were uneven and often much shorter than needed.
- **Greedy.** Only the segments seen so far were considered. A better pause just after the trigger point was never used.
- **Missed pauses.** Diarization gaps miss pauses inside a pyannote segment. Energy was only used as a last resort.
- **Hard to follow.** The soft and hard triggers, four tiers and the re-check loop made the behaviour difficult to predict.
