If you translate each small chunk on its own, you lose context. The fix is to use small chunks only for ASR, then merge them back into larger units before translating. You already know each chunk's start and end time, because you cut them yourself. So merging costs you no timing information.

Three levels of segmentation

ASR units (what you have): small, pause-based chunks. They exist only to get accurate text.
Translation units: consecutive ASR chunks from the same speaker, joined back into one passage. Close a unit when the speaker changes, at a long pause (e.g. ≥1.5–2s, which usually marks the end of a thought), or when it reaches a size cap (e.g. ~30–60s or ~10 chunks). Long pauses line up reasonably well with sentence or idea boundaries, so they partly make up for the missing punctuation.
Dubbing segments: what you finally send to TTS, each with a time slot.
How to translate a unit (best option: an LLM with chunk markers)

Send the unit's text with its chunks numbered, e.g. [1] … [2] … [3] …. Ask the LLM to:

work out the sentence boundaries itself (which replaces a punctuation model),
translate the passage as a whole,
return output segments, each tied to a contiguous range of input chunks (e.g. "chunks 2–3 → translated sentence"). Allow merging, because one sentence often spans two chunks, and Hindi→English reorders words (SOV→SVO), so a 1:1 chunk mapping often isn't possible.
Each output segment's time slot is then simply start of its first chunk → end of its last chunk. That gives you context-aware translation and usable timing for dubbing.

Context across units

Each unit is still translated separately, so also pass in:

the previous unit's source text and translation (for continuity and pronouns),
a short summary of the video and a glossary (names, technical terms, how to render code-mixed English words). This matters a lot for teaching content. It also fixes the ASR spelling inconsistencies across chunks that we discussed earlier.
Tradeoffs

Larger translation units give better translations but coarser timing slots, so TTS has more room inside a slot but sync is looser. Around 1–3 sentences per output segment is a good balance for dubbing.
The chunk-range mapping depends on the LLM following the format. You'll need validation (ranges contiguous, every chunk covered) and a retry, or a fallback to translating the whole unit as one segment.
On the mid-word drops: pause-based cutting is the right fix. Even at the 200ms fallback level you're cutting in a gap between words, so drops should be rare. They only become a problem if you're ever forced to cut where there's no pause at all.