# Implementation Plan: `cadence-fine` Dubbing Strategy (`cadence-fine_plan.md`)

## Goal
Introduce **`cadence-fine`** as the new default dubbing fitting strategy in the Studio (`/v2`) pipeline and UI. `cadence-fine` extends `cadence` with:
1. **Length-decaying progress tolerance ($\tau(T)$):** Tightens the `12%` pause-matching window as merged speaker turns grow longer, capping maximum speech drift at `±2.0s`.
2. **Piecewise tempo matching between aligned pauses (no slowdowns `< 1.0x`):** Applies per-stretch `atempo` speeds between matched pauses so phrases both **stop** when the speaker pauses (`op[j]["a"]`) and **resume** when the speaker resumes (`op[j]["b"]`).

---

## 1. Length-Decaying Progress Tolerance (`_progress_tolerance`)

### Problem
In `backend/dubbing.py`, `PROGRESS_TOLERANCE = 0.12` is a flat `12%` of a fitting unit's total voiced speech. On a short `5s` clip, `12%` is `±0.6s` (~2 words). On a `45s` merged speaker turn, `12%` balloons to **`±5.4s` of voiced speech** (~15–20 words), allowing TTS pauses to pair with unrelated pauses a full sentence away.

### Design
Add `_progress_tolerance(voiced_s: float) -> float` in `backend/dubbing.py`, combining **inverse-square-root decay** above `PROGRESS_REF_S = 8.0s` with a **hard cap on absolute speech drift** (`MAX_PROGRESS_DRIFT_S = 2.0s`):

$$\tau(T) = \min\left(0.12,\; 0.12 \sqrt{\frac{8.0}{\max(T, 8.0)}},\; \frac{2.0}{\max(T, 1.0)}\right)$$

where $T = \text{voiced\_frames} \times \text{PAUSE\_FRAME}$ is the unit's voiced duration in seconds.

| Unit Voiced Speech ($T$) | Old Flat `12%` Window | New $\tau(T)$ | Max Allowed Speech Drift ($\pm \text{s}$) |
| :--- | :--- | :--- | :--- |
| **5 s** (1 short segment) | `12.0%` (`±0.60 s`) | **`12.0%`** | **`±0.60 s`** |
| **8 s** (1 segment) | `12.0%` (`±0.96 s`) | **`12.0%`** | **`±0.96 s`** |
| **16 s** (2 merged sub-chunks) | `12.0%` (`±1.92 s`) | **`8.5%`** | **`±1.36 s`** |
| **25 s** (3 merged sub-chunks) | `12.0%` (`±3.00 s`) | **`6.8%`** | **`±1.70 s`** |
| **40 s** (4–5 merged sub-chunks) | `12.0%` (`±4.80 s`) | **`5.0%`** | **`±2.00 s`** (capped) |
| **55 s** (long merged turn) | `12.0%` (`±6.60 s`) | **`3.6%`** | **`±2.00 s`** (capped) |

---

## 2. Piecewise Tempo Matching Between Aligned Pauses (`_cadence_fill`)

### Problem
Previously, `cadence` sped up the entire `block` at a single constant `speed` (`atempo`) and only inserted silence into matched pauses. When a speaker spoke faster in one sentence and more calmly in the next (or when one sentence translated denser than the next), the single unit `speed` caused dense phrases to spill past their pause and concise phrases to rush and leave unnatural silence gaps.

### Design (`cadence-fine`)
1. **Anchor Selection:**
   - Run the DP in `_cadence_fill` (using `_progress_tolerance`) to choose the optimal monotonic sequence of anchor pause pairs `anchors = [(i_0, j_0), ..., (i_{m-1}, j_{m-1})]`.
2. **Per-Stretch Target Speeds (Strictly $\ge 1.0\times$, No Slowdowns):**
   - The `m` anchors partition the unit into `m + 1` speech stretches $(t_{0,r}, t_{1,r}) \to (o_{0,r}, o_{1,r})$:
     - Stretch `0`: `0.0 .. tp[i_0]["a"] * pf` $\to$ `lead .. op[j_0]["a"] * pf`
     - Stretch `r` (`1 .. m-1`): `tp[i_{r-1}]["b"] * pf .. tp[i_r]["a"] * pf` $\to$ `op[j_{r-1}]["b"] * pf .. op[j_r]["a"] * pf`
     - Stretch `m` (tail): `tp[i_{m-1}]["b"] * pf .. total` $\to$ `op[j_{m-1}]["b"] * pf .. span`
   - Compute each stretch's speed $v_r$:
     $$v_r = \text{clip}\!\left(\frac{t_{1,r} - t_{0,r}}{o_{1,r} - o_{0,r}},\; v_{\min},\; v_{\max}\right)$$
     where:
     - $v_{\min} = \max(1.0,\; \text{floor},\; \text{LOCAL\_SPEED\_MIN\_RATIO} \times \text{speed})$ — **never `< 1.0×`**.
     - $v_{\max} = \min(\text{MAX\_SPEED},\; \text{LOCAL\_SPEED\_MAX\_RATIO} \times \text{speed})$.
3. **Inter-Stretch Smoothing (`CADENCE_FINE_STEP = 0.15`):**
   - Run a forward and backward pass on `stretch_speeds = [v_0, ..., v_m]` so neighbouring stretches inside a unit differ by at most `0.15×` (raising the slower stretch):
     ```python
     for r in range(1, len(stretch_speeds)):
         stretch_speeds[r] = max(stretch_speeds[r], stretch_speeds[r - 1] - CADENCE_FINE_STEP)
     for r in range(len(stretch_speeds) - 2, -1, -1):
         stretch_speeds[r] = max(stretch_speeds[r], stretch_speeds[r + 1] - CADENCE_FINE_STEP)
     ```
4. **Silence-Midpoint Slicing & Piecewise Rendering:**
   - Slice `plan["block"]` at the midpoints of the anchor pauses:
     `cuts = [0] + [(tp[i]["a"] + tp[i]["b"]) // 2 for i, _ in anchors] + [len(plan["voiced"])]`
     Every cut is inside `>= 200 ms` of silence, so `atempo` never touches a voiced edge.
   - Speed up each piece `r` via `_ffmpeg_pcm(ffmpeg_bin, piece, DUB_SR, DUB_SR, _atempo_chain(v_r))` (when `v_r > 1.005`), concatenate into `y`, and define the piecewise-linear frame-to-sample map `at(f)`.
   - Grow each anchor pause `(i_r, j_r)` (up to `_matched_cap`) so speech after the pause starts at `op[j_r]["b"]`, and distribute any remaining tail time across pauses after the last anchor.
   - Record `min_stretch_speed` and `max_stretch_speed` in `c["dub"]`.

---

## 3. Backend & UI Integration

1. **`backend/dubbing.py`:**
   - Add `"cadence-fine"` to `STRATEGIES` and set `strategy: str = "cadence-fine"` as the default in `build_speed_dub`.
   - Implement `_progress_tolerance` and piecewise `atempo` rendering in `_cadence_fill`.
2. **`backend/studio.py`:**
   - Update `_strategy(body, info)` so the default strategy when none is specified is `"cadence-fine"` (instead of `"vanilla"`).
3. **`ui/index.html`:**
   - Default `#strategySelect` (around line 1915) to `'cadence-fine'`:
     `strat.value = (rec.dub && rec.dub.strategy) || 'cadence-fine';`
   - In `fillDub` (around line 2656), display `phrases ${min_stretch_speed.toFixed(2)}–${max_stretch_speed.toFixed(2)}×` in debug mode whenever a unit uses multiple stretch speeds (`max_stretch_speed - min_stretch_speed > 0.005`).
4. **`pipeline.md`:**
   - Update Stage 5 documentation to reflect `cadence-fine` as the default strategy.
