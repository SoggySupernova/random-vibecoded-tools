# automix

Automix-style transition between two audio files. It analyses both songs (beats, bars, sections, key,
how they start and end), then picks *where* to leave A, *where* to enter B, and *what kind of
transition* to use, instead of just timing a crossfade.

    pip install librosa soundfile scipy numpy pylibrb      # and ffmpeg on your PATH
    python automix.py outgoing.mp3 incoming.mp3 -o mix.wav

`pylibrb` is Rubber Band, the time-stretcher. Without it a lower-quality built-in stretcher is used.
Output is A up to the transition, the transition, then the rest of B. Use `--preview 10` to render only
10 s either side while tuning. Output format follows the extension (.wav .flac .mp3 .m4a ...).
The chosen plan and the runner-up plans are printed, with the reasons.

| flag | default | meaning |
|---|---|---|
| `--eagerness` | 0.5 | 0..1, how far the planner searches: how much of A's end and B's start it is willing to skip to land on a better phrase. 0 = keep everything, 1 = skip long intros/outros freely |
| `--overlap-bars` | auto | force the overlap length (0 = cut, 2, 4, 8) |
| `--volume` | auto | `smooth-crossfade`, `fade-in-cut-out`, `overlap` (Spotify-style short overlap, both full volume), `cut`, `cut-pause` |
| `--eq` | auto | `none` or `bass_swap` (bass handed over on one bar line) |
| `--effect` | auto | `none` or `lowpass_in` (B opens up from a low-pass filter) |
| `--max-gap` | 0.10 | largest tempo gap that will be beat-matched; beyond it the tracks are not stretched |
| `--lead-bars` / `--tail-bars` | 4 / 4 | bars A eases to the meeting tempo / B eases back |
| `--mix-out` | auto | force the exit point near this time (s) in A |
| `--stretch` | auto | `resample` (turntable-style, no artifacts, pitch follows tempo), `timestretch` (keeps pitch), `auto` resamples when the gap is <= 1.5% |
| `--fade-seconds` | 3 | fade of processed audio in/out of the untouched track |
| `--seamless` | auto | join back to back if the tracks already flow into each other; `on` / `off` force it |
| `--preview` | off | write only N seconds around the transition |

## Web UI (easiest way to try and tune)
    python server.py          # opens http://127.0.0.1:8765 (standard library only; nothing leaves your machine)

Load song A and song B (drag and drop). Each gets a waveform with bars, phrase lines, detected sections,
BPM and Camelot key. The planner's pick is shown; click **Use this**, or build your own: click a waveform
(or use the ‹ › nudge buttons) to set where A is left and where B comes in, then choose overlap, volume,
EQ and effect with the same chips as Apple's transition editor. **Render preview** plays a window around the
transition. Mark it Good / OK / Bad, add a note, **Save to log**, and **Export log** downloads
`automix_feedback.jsonl` (same format as the CLI `--log`; also appended to `feedback.jsonl` in the folder
you started the server from). Options: `--port`, `--log FILE`, `--no-browser`.

## Teaching it (command line) (choosing transitions yourself and logging them)
    python automix.py a.mp3 b.mp3 --show-analysis --preview 20 -o try.wav      # see sections, bars, times
    python automix.py a.mp3 b.mp3 --mix-out 72 --enter-at 31 --overlap-bars 4 --volume overlap \
        --effect lowpass-in --preview 20 -o try.wav --log feedback.jsonl --verdict good --note "much better"

`--mix-out` / `--enter-at` (seconds in A / B) snap to the nearest bar. Leave any flag out to let the planner
decide. With `--log` every run appends one JSON line holding both songs' analysis, the plan the tool would
have picked on its own, the plan actually rendered (with every cost term), your verdict (`good` / `ok` /
`bad`) and note. A good session is: run it with no flags and log a verdict on the automatic result, then
log the transition you would have chosen. Send me `feedback.jsonl` and I can see which cost terms disagree
with you and retune them.

## Tuning from feedback (`replay_log.py`)
    python replay_log.py feedback.jsonl [-v]

Replays a log through the current planner without audio (each log line carries both songs' analysis) and
reports, per pair, whether the planner's own pick matches the transition you rated good, or at least
doesn't repeat one you rated bad. Run it after any change to the planner's costs.

What the first real log (14 verdicts, 8 pairs) changed: B is entered at its beginning unless eagerness
is >= 0.6 (every "good" entered at or near B's start, and mid-song entries were the most common "bad");
exiting A exactly on a section boundary is rewarded; 2-bar overlaps are very slightly preferred; added
**cut + pause** (A ends, a beat or two of silence, B starts; `--volume cut-pause`); the gapless test now
tolerates tempo estimates up to 2.5% apart (with a tighter beat check); and **loudness matching**: if B is
louder than A at the seam it is turned down (up to 9 dB, never up) and eases back over 16 s
(`--no-normalise` to disable).

### Round 2 (planner v3)
The second real log (8 entries) showed the first round's tuning had mostly fit the data it was tuned on:
the replay had said it agreed with most verdicts, but only 2 of the 8 real picks were fine. Fixes made from
it: a natural cut is no longer charged a "level gap" for A's quiet fade-out (it made a mid-song cut beat the
natural end); `groove_start` (per song: the first bar where onsets lock to the beat, found from linear
onset strength; only a non-beat opening of up to 12 bars counts) so B is entered where its beat comes in
(eagerness 0 still enters at the very start); gapless joins now drop the digital silence at A's end and
B's start; a second gapless rule for soft-to-soft albums (no silence at the seam, neither side abrupt,
keys within one step); "end of A" is selectable as its own point on the waveform. Logs now carry the
exact song map and `planner_version`, so `replay_log.py` reproduces the real planner's pick exactly and
reports how faithful it was. Old logs (no map) are replayed approximately and flagged as such.

## How it works
1. **Analysis (`automix.py`, `songmap.py`).** The tempo grid is fitted to the onset envelope (the tracker
   only supplies a rough tempo), placed on the kick, and numbered into bars. Downbeats come from backbeat
   parity, bass onsets and chord changes. Per song: audible bounds, per-bar energy, intro/outro, sections
   (novelty on chroma + timbre + energy), key (as Camelot, e.g. 8B), and whether it starts or ends abruptly.
2. **Planning (`plan_transition`).** Candidate exits in A x entries in B x overlap lengths are scored on
   tempo gap, phrase alignment, how much is skipped (scaled by eagerness), loudness gap and key clash.
   A natural cut scores well when A ends abruptly and B starts abruptly.
3. **Tempo gaps.** Tempos are folded by x0.5/x2 toward each other (a half-time "boots and cats" track at
   200 BPM reads as 100). If the folded gap is still > `--max-gap`, the tracks are **not** stretched: the
   planner cuts, or uses a short unstretched overlap with a low-pass.
4. **Rendering.** Small gaps use resampling (a time-stretcher lost ~20% of the 6-16 kHz energy even at
   0.6%; resampling kept 98-100%). Larger gaps use Rubber Band with `TRANSIENTS_MIXED` (the default
   mode pumps held notes). Processed audio fades in and out of untouched audio with lag-aligned,
   energy-preserving fades, and the residual offset is measured and corrected.
5. **Gapless pairs.** Tempo within 1%, a clear beat on both sides, and B's beat is A's continued (within
   40 ms): joined back to back, bit-exact.

## Known limits
- The recipes (when to low-pass, when to overlap, when to cut) were inferred from screenshots and
  listening notes about Apple Music and Spotify, not from their actual logic.
- All testing so far used synthetic songs. The thresholds for beat-grid fit, downbeat choice, section
  and abruptness detection are heuristics and will want tuning on real music.
- Needs steady, rhythmic music. Tempo drift or live recordings fall back to the tracked beats.
- Downbeat detection is a heuristic; beat 1 vs 3 can be ambiguous, and 3/4 time is not handled.
- Resampling detunes the two tracks against each other by the tempo gap (inaudible up to ~1.5%).
- Vocal clashes are not detected.

`make_songs.py` generates structured synthetic songs for testing the planner.
