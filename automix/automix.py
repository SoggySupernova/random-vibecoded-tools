#!/usr/bin/env python3
"""
automix.py - an Apple Music "Automix"-style transition between two audio files.

    python automix.py track_a.mp3 track_b.mp3 -o mix.wav

What it does (the same recipe a DJ, or Automix, uses):
  1. Decodes both tracks (anything ffmpeg can read).
  2. Finds each track's beat grid and estimates bar starts (downbeats).
  3. Picks a phrase-aligned exit point in A and an entry point in B.
  4. Meets both tracks at a common tempo: A eases toward it before the blend,
     B starts at it and eases back to its own natural tempo afterwards
     (time-varying phase vocoder, pitch is preserved).
  5. Blends them with a bass swap: the highs/mids crossfade over the whole
     overlap, while the low end hands over from A to B on one downbeat so two
     kick drums / basslines never fight.
  6. Writes: A (up to the transition) -> blend -> B (rest of the track).
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy import signal

SR = 44100
N_FFT = 2048
HOP = 512


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load(path):
    """Decode any format to float32 stereo (2, n) at SR via ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "x.wav")
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "2", "-ar", str(SR), wav],
            capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"error: could not decode {path}\n{r.stderr.strip()}")
        y, _ = sf.read(wav, dtype="float32", always_2d=True)
    return y.T.copy()


def save(path, y):
    y = y.T
    peak = np.abs(y).max()
    if peak > 1.0:                                   # only touch the level if it would clip
        y = y * (0.98 / peak)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".flac"):
        sf.write(path, y, SR, subtype="PCM_16" if ext == ".wav" else None)
    else:  # mp3 / m4a / ogg ... through ffmpeg
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, "x.wav")
            sf.write(tmp, y, SR, subtype="PCM_16")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-b:a", "256k", path], check=True)


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
class Grid:
    """Beat grid of one track: beat times (s), downbeat times (s), tempo (BPM)."""

    def __init__(self, beats, downbeats, bpm):
        self.beats, self.downbeats, self.bpm = beats, downbeats, bpm


def analyse(y, label, verbose=True):
    import librosa
    mono = y.mean(axis=0)
    oenv = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=256)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=256, tightness=120)
    beats = librosa.frames_to_time(beat_frames, sr=SR, hop_length=256)
    if len(beats) < 16:
        sys.exit(f"error: couldn't find a steady beat in {label}; automix needs rhythmic music")
    bpm = 60.0 / np.median(np.diff(beats))

    low = signal.sosfiltfilt(signal.butter(4, 160, "low", fs=SR, output="sos"), mono)
    lenv = librosa.onset.onset_strength(y=low, sr=SR, hop_length=256)
    # Trackers sometimes lock onto off-beat hats instead of the kick (half a beat out). If shifting
    # the whole grid puts clearly more bass-onset energy on the beats, trust the kick.
    per = float(np.median(np.diff(beat_frames)))
    def score(sh):
        f = np.clip(np.round(beat_frames + sh).astype(int), 0, len(lenv) - 1)
        return float(lenv[f].mean())
    shifts = np.arange(-per / 2, per / 2 + 1e-9, 1.0)
    best_sh = max(shifts, key=score)
    if score(best_sh) > 1.3 * max(score(0.0), 1e-9):
        beat_frames = np.round(beat_frames + best_sh).astype(int)
        beats = librosa.frames_to_time(beat_frames, sr=SR, hop_length=256)
    # Beat numbers from one robust line through all beats (time vs. beat number), so a glitchy gap in
    # the tracker cannot shift the bar phase part-way through the song.
    from scipy.stats import theilslopes
    per_s = float(np.median(np.diff(beats)))
    idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(beats) / per_s)).astype(int))])
    for _ in range(12):
        slope, icpt = theilslopes(beats, idx)[:2]
        new_idx = np.round((beats - icpt) / slope).astype(int)
        if np.array_equal(new_idx, idx):
            break
        idx = new_idx
    idx -= idx.min()
    # On steady music the tracker can wander (locking half a beat out for a stretch, or missing beats in a
    # pad-only intro) but its tempo is roughly right. Fit the grid to the onset envelope itself: scan
    # tempos near the tracker's, fold the onsets at each period, keep the sharpest peak, and put the
    # grid on the kick. Music with no steady pulse folds flat and keeps the tracked beats.
    fr_t = np.arange(len(oenv)) * 256.0 / SR
    def fold(env, per, nb=96):
        pos = (fr_t % per) / per
        h = np.bincount((pos * nb).astype(int) % nb, weights=env, minlength=nb)
        return h
    best = (0.0, per_s)
    for p in per_s * (1 + np.linspace(-0.03, 0.03, 241)):
        h = fold(oenv, p)
        h = h + np.roll(h, 1) + np.roll(h, -1)
        r = h.max() / (h.mean() + 1e-9)
        if r > best[0]:
            best = (r, p)
    if best[0] > 2.4:
        slope = best[1]
        hl = fold(lenv, slope, 192)
        hl = hl + np.roll(hl, 1) + np.roll(hl, -1)
        icpt = (int(np.argmax(hl)) + 0.5) / 192 * slope
        k0 = int(np.ceil((beats[0] - icpt) / slope - 0.5))
        k1 = int(np.floor((beats[-1] - icpt) / slope + 0.5))
        ks = np.arange(k0, k1 + 1)
        beats = icpt + slope * ks
        beat_frames = np.round(beats * SR / 256).astype(int)
        idx = ks - ks.min()
        bpm = 60.0 / slope
    ph = idx % 4
    bf = np.clip(beat_frames, 0, len(lenv) - 1)
    lo = np.array([lenv[bf[ph == p]].mean() if (ph == p).any() else 0.0 for p in range(4)])
    fb = np.array([oenv[np.clip(beat_frames, 0, len(oenv) - 1)[ph == p]].mean() if (ph == p).any() else 0.0
                   for p in range(4)])
    # Chords nearly always change on beat 1: how much the harmony changes going into each beat is
    # a second, independent cue (and the only one that separates beat 1 from beat 3 when both carry a kick).
    m22 = librosa.resample(mono, orig_sr=SR, target_sr=22050)
    chroma = librosa.feature.chroma_stft(y=m22, sr=22050, n_fft=2048, hop_length=512)
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=22050, hop_length=512)
    ix = np.searchsorted(ft, beats)
    bc = np.array([chroma[:, ix[i]:max(ix[i + 1], ix[i] + 1)].mean(axis=1) for i in range(len(beats) - 1)])
    bc = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    change = np.concatenate([[0.0], 1.0 - (bc[1:] * bc[:-1]).sum(axis=1), [0.0]])   # change entering beat i
    cn = np.array([change[ph == p].mean() if (ph == p).any() else 0.0 for p in range(4)])
    cue = lo / (lo.mean() + 1e-9) + (cn / cn.mean() if cn.mean() > 1e-4 else 0)
    # Most pop/dance music has a backbeat (snare/clap on 2 and 4): the full-band onset energy is clearly
    # stronger on one parity of beats. Beat 1 is then one of the *other* two beats, and the cues pick which.
    par = [(fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2]
    if max(par) > 1.25 * min(par):
        backbeat = int(np.argmax(par))
        phase = max((p for p in range(4) if p % 2 != backbeat), key=lambda p: cue[p])
    else:
        phase = int(np.argmax(cue))
    downbeats = beats[ph == phase]
    if verbose:
        print(f"  {label}: {bpm:6.1f} BPM, {len(beats)} beats, {len(downbeats)} bars")
    return Grid(beats, downbeats, bpm)


def local_bpm(g, t0, t1):
    """
    Tempo from a robust line fit (Theil-Sen) through the beat times in [t0, t1].
    The beat tracker quantises to ~6 ms, so a median of single intervals can be off by
    ~0.2-1% on a perfectly steady track; fitting many beats is ~20x more precise, and
    using only the region around the transition tracks tempo drift in live recordings.
    """
    from scipy.stats import theilslopes
    sel = g.beats[(g.beats >= t0) & (g.beats <= t1)]
    if len(sel) < 8:
        sel = g.beats
    return 60.0 / theilslopes(sel, np.arange(len(sel)))[0]


def seam_beat_offset(a, b, tA, tB, span=10.0):
    """
    Where does the beat fall at the A|B seam, according to A's last `span` seconds and
    according to B's first `span` seconds? Both are measured the same way (phase of the
    tempo-period component of the onset envelope, extrapolated to the seam), so any bias of
    the method cancels out - unlike comparing two beat-tracker outputs, which may lock onto
    different things (kick vs hats). Returns the disagreement in ms (0 = seamless).
    """
    import librosa
    hop = 128

    def phase_at_seam(seg, period, sign):
        env = librosa.onset.onset_strength(y=seg.mean(0), sr=SR, hop_length=hop)
        t = np.arange(len(env)) * hop / SR
        t = t - len(seg[0]) / SR if sign < 0 else t       # A: times <= 0, B: times >= 0
        e = env - env.mean()
        comb = lambda per: np.sum(e * np.exp(-2j * np.pi * t / per))
        z = comb(period)
        # Confidence = how far the beat-period component stands above the same measurement
        # at nearby wrong periods (~1 for noise / no beat, well above for a real beat).
        base = np.median([np.abs(comb(period * f)) for f in (0.90, 0.93, 0.95, 1.05, 1.07, 1.10)])
        coherence = float(np.abs(z) / (base + 1e-9))
        return np.angle(z) / (2 * np.pi) * period, coherence      # seconds into the beat period

    n = int(span * SR)
    pa, pb = 60.0 / tA, 60.0 / tB
    oa, ca = phase_at_seam(a[:, -n:], pa, -1)
    ob, cb = phase_at_seam(b[:, :n], pb, +1)
    p = (pa + pb) / 2
    d = (oa - ob) % p
    if d > p / 2:
        d -= p
    return d * 1000, min(ca, cb)


def detect_seamless(a, b, tA, tB):
    """
    Do these two tracks already flow into each other (gapless album / continuous mix)?
    Evidence required: (1) the same tempo, tightly - unrelated songs rarely agree to <1%;
    (2) a clear beat on both sides of the seam; (3) the beat carries across the seam, i.e.
    B's grid is A's grid continued. A fading last note or a new note starting in B is fine:
    that is how gapless pairs normally sound, so level is deliberately not tested.
    Returns (bool, reason string).
    """
    # Tempo estimates near a track's edge are noisy (fades, ambient tails): feedback showed a pair that really
    # does flow reading 1.4% apart. Allow up to 2.5%, but then ask for a tighter beat match at the seam.
    gap = abs(tA / tB - 1)
    if gap > 0.025:
        return False, f"tempos differ ({tA:.1f} vs {tB:.1f} BPM)"
    off_ms, coherence = seam_beat_offset(a, b, tA, tB)
    if coherence < 1.8:
        return False, "no clear beat at the seam to judge by"
    if abs(off_ms) > (40 if gap <= 0.01 else 30):
        return False, f"beat grids don't continue ({off_ms:+.0f} ms off)"
    return True, f"same tempo, and A's beat carries straight into B ({off_ms:+.0f} ms)"


def detect_soft_flow(A, B, a, b):
    """
    Gapless albums with no steady beat (ambient, folk, live): A fades out softly and B fades in softly with
    no digital silence between them, in compatible keys. The beat test above cannot judge these.
    Silence at either end rules it out (that is a track gap, not a flow).
    """
    from songmap import key_distance
    tail, head = a.shape[1] / SR - A.t1, B.t0
    if tail > 0.25 or head > 0.25:
        return False, f"{max(tail, head):.1f} s of silence at the seam"
    if A.ends_abruptly or B.starts_abruptly:
        return False, "one side starts/ends abruptly"
    if key_distance(A.key, B.key) > 1:
        return False, f"keys {A.key} and {B.key} clash"
    return True, f"both sides are soft with no gap between them, keys {A.key} / {B.key}"


def join_trimmed(a, b, A, B):
    """Back-to-back join that first drops the digital silence at the end of A and the start of B."""
    return join_gapless(a[:, :int(A.t1 * SR)], b[:, int(B.t0 * SR):])


def join_gapless(a, b):
    """Plain concatenation; only touch the samples if there's an audible step at the seam."""
    step = float(np.abs(a[:, -1] - b[:, 0]).max())
    typical = float(np.abs(np.diff(a[:, -4096:], axis=1)).max())
    if step > 2 * typical:                           # discontinuity -> ~3 ms dip hides the click
        n = 128
        a = a.copy(); b = b.copy()
        a[:, -n:] *= np.linspace(1, 0, n)
        b[:, :n] *= np.linspace(0, 1, n)
    return np.concatenate([a, b], axis=1)


def fold_tempo(bpm_b, bpm_a):
    """Return factor k in {0.5,1,2} so bpm_b*k is closest to bpm_a (octave errors)."""
    best = min((0.5, 1.0, 2.0), key=lambda k: abs(np.log2(bpm_b * k / bpm_a)))
    return best


def rebase_grid(g, k):
    """Express a grid in a doubled/halved metrical level (k=2 or 0.5)."""
    if k == 1.0:
        return g
    if k == 2.0:  # insert half-beat midpoints
        mids = (g.beats[:-1] + g.beats[1:]) / 2
        beats = np.sort(np.concatenate([g.beats, mids]))
    else:         # keep every other beat
        beats = g.beats[::2]
    # keep the same downbeat times (they are still bar starts, bars just hold 4 new beats)
    return Grid(beats, g.downbeats, g.bpm * k)


# ----------------------------------------------------------------------------
# Time-varying phase vocoder (pitch-preserving tempo change with a speed curve)
# ----------------------------------------------------------------------------
W_N = 2048          # WSOLA frame (46 ms: > 2 periods of a 50 Hz bass note)
W_HS = W_N // 2     # synthesis hop
W_TOL = 192         # +/- search radius in samples (4.4 ms): bounds local timing error


def warp_rb(y, speed_fn, block=512):
    """
    Pitch-preserving tempo change with a time-varying speed using Rubber Band (real-time
    mode so the ratio can change while it runs). y: (2, n); speed_fn(t_out_seconds) -> speed
    (1.05 = 5% faster). Output time t maps to input time integral(speed) to within ~2 ms.

    Settings were chosen by measurement on drums + sustained chord material: the default
    "crisp" transient mode (and the R3 engine) reset the phase of held notes at every drum hit,
    which pumps the chord at the beat rate - an audible ratchet (12-15% amplitude wobble).
    TRANSIENTS_MIXED keeps the held note at the unprocessed level (0.6%) with the same drum
    sharpness. Unlike the WSOLA fallback it also doesn't splice.
    """
    from pylibrb import RubberBandStretcher, Option
    opts = (Option.PROCESS_REALTIME | Option.ENGINE_FASTER | Option.TRANSIENTS_MIXED
            | Option.CHANNELS_TOGETHER)
    rb = RubberBandStretcher(SR, y.shape[0], opts, 1.0, 1.0)
    pad, delay = rb.get_preferred_start_pad(), rb.get_start_delay()
    n = y.shape[1]
    y32 = np.ascontiguousarray(y, dtype=np.float32)
    outs = []

    def drain():
        a = rb.available()
        if a > 0:
            outs.append(rb.retrieve(a))

    if pad > 0:
        rb.process(np.zeros((y.shape[0], pad), np.float32), False)
        drain()
    pos, i0, k = 0.0, 0, 0
    while i0 < n:
        s = float(speed_fn(k * block / SR))
        rb.time_ratio = 1.0 / s
        pos += s * block
        i1 = min(n, int(pos))
        k += 1
        if i1 <= i0:
            continue
        rb.process(np.ascontiguousarray(y32[:, i0:i1]), i1 >= n)
        drain()
        i0 = i1
    drain()
    return np.concatenate(outs, axis=1)[:, delay:].astype(np.float64)


try:
    import pylibrb  # noqa: F401
    HAVE_RB = True
except ImportError:
    HAVE_RB = False


_SINC_TAPS, _SINC_PHASES = 32, 512


def _sinc_table():
    """Fractional-delay filter bank: windowed sinc (Kaiser), full band so that an integer
    position is an exact copy of the input sample (no filtering at speed 1.0)."""
    from scipy.special import i0
    beta, half = 9.0, _SINC_TAPS // 2
    offs = np.arange(-half + 1, half + 1)                   # -15 .. 16
    d = np.arange(_SINC_PHASES + 1)[:, None] / _SINC_PHASES   # fractional position 0..1
    x = d - offs[None, :]                                   # distance from target to each tap
    w = np.sinc(x) * i0(beta * np.sqrt(np.clip(1 - (x / half) ** 2, 0, 1))) / i0(beta)
    return offs, w / w.sum(axis=1, keepdims=True)


def warp_varispeed(y, speed_fn):
    """
    Tempo change by plain resampling (like a turntable pitch fader): the pitch moves with
    the speed (1% = 17 cents), but there is no stretching algorithm at all, so nothing
    gets smeared or softened. Use for small tempo gaps. Output time t maps to input time
    integral(speed) exactly (zero latency); at speed 1.0 the output is a bit-exact copy.
    """
    n = y.shape[1]
    grid = np.arange(0, 2 * n / SR + 1, 0.001)
    sp = np.array([float(speed_fn(t)) for t in grid])
    m_max = int(n / max(sp.min(), 0.25)) + 1
    s = np.interp(np.arange(m_max) / SR, grid, sp)
    p = np.concatenate([[0.0], np.cumsum(s)[:-1]])
    p = p[p < n - _SINC_TAPS]
    offs, table = _sinc_table()
    half = _SINC_TAPS // 2
    yp = np.pad(y, ((0, 0), (half, half + 1)))
    out = np.zeros((y.shape[0], len(p)))
    for c0 in range(0, len(p), 1 << 16):                    # chunked: bounded memory
        pc = p[c0:c0 + (1 << 16)]
        i = np.floor(pc).astype(np.int64)
        ph = (pc - i) * _SINC_PHASES
        j = np.floor(ph).astype(np.int64)
        a = (ph - j)[:, None]
        w = (1 - a) * table[j] + a * table[j + 1]           # (m, taps), linear between phases
        idx = (i + half)[:, None] + offs[None, :]
        for ch in range(y.shape[0]):
            out[ch, c0:c0 + len(pc)] = np.einsum("mk,mk->m", yp[ch][idx], w)
    return out


STRETCH_MODE = "auto"      # "auto" | "resample" | "timestretch"; set by automix()


def warp_stereo(y, speed_fn, mode=None):
    """
    Time-varying tempo change. mode "resample": varispeed (pitch follows tempo, zero artifacts).
    mode "timestretch": pitch-preserving, Rubber Band if installed else the WSOLA fallback.
    """
    mode = mode or STRETCH_MODE
    if mode == "resample":
        return warp_varispeed(y, speed_fn)
    return warp_rb(y, speed_fn) if HAVE_RB else warp_wsola(y, speed_fn)


def warp_wsola(y, speed_fn):
    """
    Fallback stretcher (used only if pylibrb is missing). Pitch-preserving tempo change
    with a time-varying speed, using WSOLA
    (waveform-similarity overlap-add). y: (2, n). speed_fn(t_out_seconds) -> speed
    (1.0 = unchanged, 1.05 = 5% faster). Output time 0 == input time 0, and output time t
    maps to input time integral(speed), so beat positions can be computed analytically.

    Why WSOLA and not a phase vocoder: it splices *real* audio at the points where the
    waveform best lines up, so kick/snare/hat attacks stay crisp (a phase vocoder
    re-synthesises every frame and smears transients, which sounds mushy even at ~1%).
    With speed == 1 the best match is the natural continuation, i.e. a bit-exact copy.
    """
    n = y.shape[1]
    x = y.mean(axis=0)                                  # similarity is judged on the mono sum
    csum = np.concatenate([[0.0], np.cumsum(x * x)])
    win = np.sin(np.pi * (np.arange(W_N) + 0.5) / W_N) ** 2   # Hann-like, never exactly 0

    starts = []                                         # chosen analysis start per frame
    nominal, prev, k = 0.0, None, 0
    while True:
        if prev is None:
            c = 0
        else:
            nominal += float(speed_fn((k - 1) * W_HS / SR)) * W_HS
            ref_pos = prev + W_HS                       # natural continuation of last frame
            if ref_pos + W_N > n:
                break
            lo = int(max(0, round(nominal) - W_TOL))
            hi = int(min(n - W_N, round(nominal) + W_TOL))
            if hi < lo:
                break
            ref = x[ref_pos:ref_pos + W_N]
            seg = x[lo:hi + W_N]
            xc = signal.fftconvolve(seg, ref[::-1], mode="valid")      # len = hi-lo+1
            en = csum[lo + W_N:hi + W_N + 1] - csum[lo:hi + 1]
            c = lo + int(np.argmax(xc / np.sqrt(en + 1e-9)))
        starts.append(c)
        prev = c
        k += 1
    nf = len(starts)
    out = np.zeros((y.shape[0], (nf - 1) * W_HS + W_N))
    wsum = np.zeros(out.shape[1])
    for i, c in enumerate(starts):
        o = i * W_HS
        out[:, o:o + W_N] += y[:, c:c + W_N] * win
        wsum[o:o + W_N] += win
    return out / np.maximum(wsum, 1e-6)


def ramp_speed(s0, s1, T, after):
    """Linear speed ramp s0->s1 over T seconds, then constant `after`."""
    return lambda t: s0 + (s1 - s0) * t / T if t < T else after


# ----------------------------------------------------------------------------
# Mixing helpers
# ----------------------------------------------------------------------------
def split_bands(y, fc=180.0):
    sos = signal.butter(4, fc, "low", fs=SR, output="sos")
    low = signal.sosfiltfilt(sos, y, axis=-1)
    return low, y - low


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sweep_lowpass(b, f0=250.0, f_end=22000.0, frac=0.85):
    """A low-pass filter that opens from f0 up to wide open over the first `frac` of the segment
    (log-spaced sweep), built by interpolating between fixed filters so there are no filter-state
    glitches. At the end it is the untouched signal, so it joins the rest of the track seamlessly."""
    n = b.shape[1]
    t = np.linspace(0, 1, n)
    cuts = np.geomspace(f0, 16000.0, 10)
    copies = [signal.sosfiltfilt(signal.butter(2, c, "low", fs=SR, output="sos"), b, axis=-1) for c in cuts]
    copies.append(b)
    axis = np.log(np.append(cuts, f_end))
    fc = f0 * (f_end / f0) ** np.clip(t / frac, 0, 1)
    pos = np.interp(np.log(fc), axis, np.arange(len(axis)))
    k = np.clip(np.floor(pos).astype(int), 0, len(copies) - 2)
    w = pos - k
    stack = np.stack(copies)                                  # (K, ch, n)
    idx = np.arange(n)
    return stack[k, :, idx].T * (1 - w) + stack[k + 1, :, idx].T * w


def level_cap(mix, a, b, ceil_db=1.5, win=0.1):
    """Stacking two loud tracks can add up to +6 dB; keep the blend within ceil_db of the louder
    input (smoothed, so no pumping, and exactly 1.0 at the edges where the mix equals one input)."""
    w = max(1, int(win * SR))
    k = np.ones(w) / w
    pw = lambda x: np.convolve((x ** 2).mean(0), k, "same")
    env = np.sqrt(np.maximum(pw(mix), 1e-12))
    cap = 10 ** (ceil_db / 20) * np.sqrt(np.maximum(np.maximum(pw(a), pw(b)), 1e-12))
    g = np.minimum(1.0, cap / env)
    m = max(1, int(0.3 * SR))
    g = np.convolve(np.pad(g, (m, m), mode="edge"), np.ones(m) / m, "same")[m:-m]
    return mix * g


def blend(a, b, volume="smooth_crossfade", eq="bass_swap", effect="none"):
    """
    a, b: (2, n), the overlap region of A and B, already time-aligned.
      volume: smooth_crossfade (equal-power) | fade_in_cut_out (B rises, A holds then cuts) |
              overlap (both at full level; A cuts at the end, B is in from the start)
      eq:     bass_swap (the low end changes hands once, mid-way) | none
      effect: lowpass_in (B enters through a filter that opens) | none
    Every curve starts as pure A and ends as pure B, so the blend joins the surrounding audio
    without a seam.
    """
    n = a.shape[1]
    t = np.linspace(0, 1, n)
    b0 = b
    if effect == "lowpass_in":
        b = sweep_lowpass(b)
    m_out, m_in = max(1, int(0.015 * SR)), max(1, int(0.005 * SR))
    if volume == "fade_in_cut_out":
        gb = smoothstep(t / 0.7)
        ga = np.ones(n)
        ga[-m_out:] = np.linspace(1, 0, m_out)
    elif volume == "overlap":
        ga, gb = np.ones(n), np.ones(n)
        ga[-m_out:] = np.linspace(1, 0, m_out)
        gb[:m_in] = np.linspace(0, 1, m_in)
    else:  # smooth_crossfade; B's highs arrive slightly ahead of A leaving, as a DJ would do
        x = smoothstep(t * 1.15)
        ga, gb = np.cos(x * np.pi / 2), np.sin(x * np.pi / 2)
    if eq == "bass_swap":
        a_lo, a_hi = split_bands(a)
        b_lo, b_hi = split_bands(b)
        lo_b = smoothstep((t - 0.5) / 0.06 + 0.5)
        out = a_lo * (1 - lo_b) + b_lo * lo_b + a_hi * ga + b_hi * gb
    else:
        out = a * ga + b * gb
    return level_cap(out, a, b0)


def crossfade_concat(x, y, nfade):
    nfade = min(nfade, x.shape[1], y.shape[1])
    w = np.linspace(0, 1, nfade)
    mid = x[:, -nfade:] * (1 - w) + y[:, :nfade] * w
    return np.concatenate([x[:, :-nfade], mid, y[:, nfade:]], axis=1)


def measure_lag(proc, raw, max_ms=20.0):
    """
    By how many samples does `proc` lag `raw` (proc[n + k] ~ raw[n]) when both are meant to be the
    same audio? Judged on the band below 2 kHz, where a stretcher's output stays phase-coherent.
    Rubber Band, for instance, ends a tempo ramp ~2.5 ms late; a crossfade between audio that is
    misaligned by that much cancels the bass and mids almost completely (correlation ~0).
    """
    lp = signal.butter(4, 2000, "low", fs=SR, output="sos")
    p = signal.sosfiltfilt(lp, proc.mean(0))
    r = signal.sosfiltfilt(lp, raw.mean(0))
    n = min(len(p), len(r))
    p, r = p[:n], r[:n]
    xc = signal.correlate(p, r, "full", method="fft")
    mid, w = n - 1, int(max_ms / 1000 * SR)
    seg = xc[mid - w: mid + w + 1]
    if seg.max() <= 0:
        return 0
    return int(np.argmax(seg)) - w


def fade_mix(first, second, w):
    """
    Crossfade first -> second (w: 0..1 weight of `second`) keeping the *energy* constant given how
    correlated the two actually are. A plain linear fade dips ~3 dB mid-way if the highs of the two
    signals are unrelated (a stretcher re-synthesises them), and that dip is audible as a pump.
    """
    hp = signal.butter(4, 1500, "high", fs=SR, output="sos")
    a = signal.sosfiltfilt(hp, first.mean(0))
    b = signal.sosfiltfilt(hp, second.mean(0))
    rho = float(np.clip(np.corrcoef(a, b)[0, 1], 0, 1)) if len(a) > 16 else 1.0
    g = 1.0 / np.sqrt((1 - w) ** 2 + w ** 2 + 2 * rho * w * (1 - w))
    return (first * (1 - w) + second * w) * g


def estimate_lag(a_over, b_over, max_ms=60.0):
    """
    Measure how late B's rhythm is relative to A's in the (already tempo-matched)
    overlap stems, by cross-correlating their onset envelopes. Beat trackers are only
    good to ~10-30 ms; this fixes the residual by looking at the actual audio.
    Returns lag in samples (positive = B late), or 0 if there's no confident match.
    """
    import librosa
    hop = 64
    ea = librosa.onset.onset_strength(y=a_over.mean(0), sr=SR, hop_length=hop, n_fft=1024)
    eb = librosa.onset.onset_strength(y=b_over.mean(0), sr=SR, hop_length=hop, n_fft=1024)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    denom = np.sqrt((ea ** 2).sum() * (eb ** 2).sum()) + 1e-9
    maxlag = int(max_ms / 1000 * SR / hop)
    lags = np.arange(-maxlag, maxlag + 1)
    corr = np.array([(ea[max(0, -l):n - max(0, l)] * eb[max(0, l):n - max(0, -l)]).sum()
                     for l in lags]) / denom
    i = int(np.argmax(corr))
    if corr[i] < 0.15:
        return 0
    frac = 0.0
    if 0 < i < len(corr) - 1:                      # sub-frame parabolic refinement
        y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
        d = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / d if d != 0 else 0.0
    # corr at lag l pairs ea[t] with eb[t + l]: B's event is l frames after A's => B late
    return int(round((lags[i] + frac) * hop))


def first_loud_downbeat(y, g):
    """First downbeat where the track has actually started (skip silent lead-in)."""
    mono = np.abs(y.mean(axis=0))
    win = SR // 4
    env = np.sqrt(np.convolve(mono ** 2, np.ones(win) / win, "same"))
    thr = 0.15 * np.percentile(env, 95)
    for d in g.downbeats:
        if env[min(int(d * SR), len(env) - 1)] > thr:
            return d
    return g.downbeats[0]


# ----------------------------------------------------------------------------
# The automix
# ----------------------------------------------------------------------------
def _pad_to(x, n):
    return x if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))


def render_cut(a, b, plan, A, B):
    """No overlap. At the natural seam (A plays out, B starts) it is a plain join with the digital
    silence at either end trimmed; elsewhere A stops on a bar line and B starts on one."""
    if plan.natural:
        head, tail = a[:, :int(A.t1 * SR)], b[:, int(B.t0 * SR):]
        if plan.pause_s > 0:
            gap = np.zeros((a.shape[0], int(plan.pause_s * SR)), dtype=a.dtype)
            return np.concatenate([head, gap, tail], axis=1), dict(overlap_start=A.t1, overlap_len=plan.pause_s, bpm=plan.tempo_a)
        return join_gapless(head, tail), dict(overlap_start=A.t1, overlap_len=0.0, bpm=plan.tempo_a)
    ia, ib = int(plan.exit_t * SR), int(plan.entry_t * SR)
    head, tail = a[:, :ia].copy(), b[:, ib:].copy()
    m = int(0.008 * SR)
    head[:, -m:] *= np.linspace(1, 0, m)
    tail[:, :m] *= np.linspace(0, 1, m)
    gap = np.zeros((a.shape[0], int(plan.pause_s * SR)), dtype=a.dtype)    # "cut + pause": a beat or two of silence
    return np.concatenate([head, gap, tail], axis=1), dict(overlap_start=plan.exit_t, overlap_len=plan.pause_s, bpm=plan.tempo_a)


def render_unsynced(a, b, plan):
    """Tempos too far apart to beat-match: no time-stretching at all. A and B both play at their own
    tempo for a few seconds, then B carries on untouched."""
    ov = int(plan.overlap_s * SR)
    ia, ib = int(plan.exit_t * SR), int(plan.entry_t * SR)
    over = blend(_pad_to(a[:, ia:ia + ov], ov), _pad_to(b[:, ib:ib + ov], ov), plan.volume, "none", plan.effect)
    out = np.concatenate([a[:, :ia], over, b[:, ib + ov:]], axis=1)
    return out, dict(overlap_start=plan.exit_t, overlap_len=ov / SR, bpm=plan.tempo_a)


def render_sync(a, b, plan, lead_bars, tail_bars, stretch, fade_s, verbose):
    """Beat-matched overlap: both tracks meet at a common tempo (A eases toward it, B eases back
    afterwards), the beats are locked, and the blend uses the planned volume/EQ/effect."""
    global STRETCH_MODE
    sA, dB, overlap_bars = plan.exit_t, plan.entry_t, plan.bars
    tA, tB = plan.tempo_a, plan.tempo_b
    m = float(np.sqrt(tA * tB))                 # meeting tempo
    mA, mB = m / tA, m / tB                     # speed applied to A / B during the blend
    # If the tempos already agree to within ~6 ms of drift over the overlap, change nothing.
    if overlap_bars * 4 * 60.0 / m * abs(tB / tA - 1) < 0.006:
        m, mA, mB = tA, 1.0, 1.0
        print("  tempos match; no time-stretching needed")
    # How to change tempo. Resampling shifts pitch with tempo, and the two tracks move in opposite
    # directions, so they end up detuned against each other by the tempo gap (1.5% = 26 cents).
    # That is inaudible for small gaps and wrong for big ones; there, keep pitch and time-stretch.
    gap = abs(tB / tA - 1)
    mode = stretch if stretch != "auto" else ("resample" if gap <= 0.015 else "timestretch")
    STRETCH_MODE = mode
    if gap > 1e-9 and verbose:
        if mode == "resample":
            print(f"  tempo change by resampling (the two tracks end up {1200 * np.log2(1 + gap):.0f} cents apart in pitch)")
        else:
            print(f"  tempo change by pitch-preserving time-stretch ({'Rubber Band' if HAVE_RB else 'WSOLA'})")
    bar_m = 4 * 60.0 / m
    L = overlap_bars * bar_m                    # overlap length (output seconds)
    T_lead = lead_bars * bar_m                  # A's ease-in ramp (output seconds)
    T_tail = tail_bars * bar_m                  # B's ease-out ramp (output seconds)
    if T_lead * (1 + mA) / 2 > sA - 0.25:       # leaving A early in the song: shorten the ramp to fit
        T_lead = max(0.0, (sA - 0.25) * 2 / (1 + mA))
    X = T_lead * (1 + mA) / 2                   # input seconds of A consumed by the lead ramp
    in_len_B = L * mB + T_tail * (1 + mB) / 2   # input seconds of B consumed by overlap + ramp
    iendB = dB + in_len_B

    # ---- render A: untouched head, eased lead-in, overlap region ----------------
    i0 = int((sA - X) * SR)
    iA_end = int((sA + L * mA) * SR)
    # The processed audio starts `pre` seconds before the tempo ramp, at speed 1.0, and is faded
    # in over that whole stretch. At speed 1.0 processed and raw are time-aligned, so this is a
    # smooth change of texture rather than a step the ear can hear.
    pre = min(int(fade_s * SR), i0)
    pre_s = pre / SR
    need = iA_end + SR - (i0 - pre)
    a_seg_in = _pad_to(a[:, i0 - pre:iA_end + SR], need)
    fnA = lambda t: 1.0 if t < pre_s else ((1 + (mA - 1) * (t - pre_s) / T_lead) if t < pre_s + T_lead else mA)
    a_w = warp_stereo(a_seg_in, fnA)
    kA = measure_lag(a_w[:, :pre], a[:, i0 - pre:i0]) if pre > SR // 2 else 0
    if kA > 0:                                   # processed stream is late -> start it earlier
        a_w = a_w[:, kA:]
    elif kA < 0:
        a_w = np.pad(a_w, ((0, 0), (-kA, 0)))
    nA = int((T_lead + L) * SR)
    a_seg = _pad_to(a_w[:, pre:pre + nA], nA)
    nLead = int(T_lead * SR)
    a_lead, a_over = a_seg[:, :nLead], a_seg[:, nLead:]
    wf = smoothstep(np.linspace(0, 1, pre)) if pre > 0 else np.zeros(0)
    a_fade = fade_mix(a[:, i0 - pre:i0], a_w[:, :pre], wf) if pre > 0 else a[:, i0:i0]
    a_head = np.concatenate([a[:, :i0 - pre], a_fade], axis=1)

    # ---- render B: overlap at m, ease back to native tempo, fade back to untouched ----
    j0 = int(dB * SR)
    j_end = int(iendB * SR)
    post = max(0, min(int(fade_s * SR), b.shape[1] - j_end - SR))
    b_seg_in = b[:, j0:j_end + post + 2 * N_FFT + SR]
    fnB = lambda t: mB if t < L else (mB + (1 - mB) * (t - L) / T_tail if t < L + T_tail else 1.0)
    b_seg = warp_stereo(b_seg_in, fnB)
    nB = int((L + T_tail) * SR)
    nOver = a_over.shape[1]

    # Fine alignment: measure the real offset between the two stems and slide B to fix it.
    lag = estimate_lag(a_over, b_seg[:, :nOver])
    if lag > 0:                                  # B late -> start it earlier
        b_seg = b_seg[:, lag:]
    elif lag < 0:                                # B early -> delay it
        b_seg = np.pad(b_seg, ((0, 0), (-lag, 0)))
    if verbose:
        print(f"  fine alignment: shifted B by {-lag / SR * 1000:+.1f} ms")
    e = nB - lag                                 # index in b_seg where content == B's raw j_end
    b_seg = _pad_to(b_seg, e + post)
    b_over, b_ramp = b_seg[:, :nOver], b_seg[:, nOver:e]
    proc = b_seg[:, e:e + post]
    k = measure_lag(proc, b[:, j_end:j_end + post]) if post > SR // 2 else 0
    k = int(np.clip(k, -(j_end), b.shape[1] - j_end - post))      # stay inside the track
    # processed audio is k samples late; take the raw audio from the same (shifted) position so the
    # fade is between aligned audio, and carry on from there: no click, no retiming of B
    wb = smoothstep(np.linspace(0, 1, post)) if post > 0 else np.zeros(0)
    b_fade = fade_mix(proc, b[:, j_end - k:j_end - k + post], wb) if post > 0 else proc
    b_rest = b[:, j_end + post - k:]

    over = blend(a_over[:, :b_over.shape[1]], b_over[:, :a_over.shape[1]], plan.volume, plan.eq, plan.effect)
    # over ends on pure B and b_ramp is the same stream continuing: plain concatenation
    out = np.concatenate([a_head, a_lead, over, b_ramp, b_fade, b_rest], axis=1)
    return out, dict(overlap_start=(i0 + nLead) / SR, overlap_len=nOver / SR, bpm=m)


def song_summary(S):
    from songmap import to_dict as songmap_to_dict
    """Everything the planner knows about a song, as plain numbers (for logs and --show-analysis)."""
    r = lambda x: None if x is None else round(float(x), 2)
    return dict(
        duration_s=r(S.dur), audible_s=[r(S.t0), r(S.t1)], bars=int(S.nbars), bar_s=r(S.bar_len),
        bpm_start=r(S.tempo_at(S.t0 + 15)), bpm_end=r(S.tempo_at(S.t1 - 15)),
        key=S.key, key_conf=r(S.key_conf), intro_end_bar=int(S.intro_end), outro_start_bar=int(S.outro_start),
        section_bars=[int(j) for j in sorted(S.boundaries())],
        section_times_s=[r(S.bar_time(j)) for j in sorted(S.boundaries()) if j < S.nbars],
        starts_abruptly=bool(S.starts_abruptly), ends_abruptly=bool(S.ends_abruptly),
        start_level_db=r(S.start_level), end_level_db=r(S.end_level),
        energy_db_per_bar=[round(float(x), 1) for x in S.energy],
        groove_start_bar=int(S.groove_start), file_tail_s=r(S.dur - S.t1),
        map=songmap_to_dict(S))


def print_analysis(label, S):
    d = song_summary(S)
    print(f"--- {label}: {d['bars']} bars of {d['bar_s']}s, {d['bpm_start']} -> {d['bpm_end']} BPM, key {d['key']}, "
          f"{'abrupt' if d['starts_abruptly'] else 'soft'} start / {'abrupt' if d['ends_abruptly'] else 'soft'} end")
    print(f"    intro ends bar {d['intro_end_bar']} ({S.bar_time(d['intro_end_bar']):.1f}s), "
          f"outro starts bar {d['outro_start_bar']} ({S.bar_time(min(d['outro_start_bar'], S.nbars - 1)):.1f}s)")
    print("    sections (bar @ seconds): " + ", ".join(f"{b}@{t}" for b, t in zip(d["section_bars"], d["section_times_s"])))


def plan_dict(p):
    return dict(leave_a_s=round(float(p.exit_t), 2), enter_b_s=round(float(p.entry_t), 2), bars=int(p.bars),
                overlap_s=round(float(p.overlap_s), 2), beat_matched=bool(p.sync), volume=p.volume, eq=p.eq,
                effect=p.effect, natural_cut=bool(p.natural), tempo_gap=round(float(p.gap), 4),
                tempo_a=round(float(p.tempo_a), 2), tempo_b_folded=round(float(p.tempo_b), 2),
                cost=round(float(p.cost), 3), cost_terms=p.parts)


def write_log(path, A, B, eagerness, max_gap, force, auto_plan, plan, a, b, verdict, note, stretch):
    import json, time
    from songmap import PLANNER_VERSION
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), planner_version=PLANNER_VERSION, verdict=verdict, note=note,
               eagerness=eagerness, max_gap=max_gap, stretch=stretch, user_forced=force,
               auto_plan=plan_dict(auto_plan), rendered_plan=plan_dict(plan),
               A=song_summary(A), B=song_summary(B))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def analyse_track(y, label, verbose=False):
    """Beat grid + full song map for one track (the slow part; do it once per song)."""
    from songmap import analyse_song
    return analyse_song(y, analyse(y, label, verbose=False), verbose=verbose, label=label)


def _level_db(y, t0, t1, pct):
    """Loudness (dB) of y between t0 and t1: a percentile of 1-second RMS windows (robust to fades and gaps)."""
    m = y.mean(axis=0)
    i0, i1 = max(0, int(t0 * SR)), min(len(m), int(t1 * SR))
    if i1 - i0 < SR // 2:
        return None
    seg = m[i0:i0 + ((i1 - i0) // SR) * SR] if i1 - i0 >= SR else m[i0:i1]
    w = seg[: (len(seg) // SR) * SR].reshape(-1, SR) if len(seg) >= SR else seg[None, :]
    return float(np.percentile(20 * np.log10(np.sqrt((w ** 2).mean(axis=1)) + 1e-6), pct))


def match_loudness(a, b, plan, overlap_s, lo_db=-9.0, hi_db=0.0, ramp_s=16.0):
    """
    Bring B's level near the transition in line with A's, then let it ease back to its natural level.
    A's reference is the louder part of the 24 s before the exit (so a fading outro doesn't pull B up);
    B's is the louder part of the first 16 s after the entry. B is only ever turned down (by up to 9 dB),
    never up: a quiet intro should stay quiet. Returns (b_adjusted, gain_db).
    """
    la = _level_db(a, plan.exit_t - 24, plan.exit_t, 75)
    lb = _level_db(b, plan.entry_t, plan.entry_t + 16, 75)
    if la is None or lb is None:
        return b, 0.0
    g = float(np.clip(la - lb, lo_db, hi_db))
    if abs(g) < 1.0:
        return b, 0.0
    hold = plan.entry_t + overlap_s + 4.0                       # keep the gain through the overlap
    t = np.arange(b.shape[1]) / SR
    env_db = np.where(t <= hold, g, g * np.clip(1 - (t - hold) / ramp_s, 0, 1))
    return (b * (10 ** (env_db / 20)).astype(np.float32)[None, :]).astype(b.dtype), round(g, 1)


def render_plan(a, b, plan, A, B, lead_bars=4, tail_bars=4, stretch="auto", fade_s=3.0, verbose=False,
                normalise=True):
    """Render one planned transition. Returns (audio, meta)."""
    gain_db = 0.0
    if normalise:
        b, gain_db = match_loudness(a, b, plan, plan.bars * A.bar_len if (plan.sync and plan.bars) else plan.overlap_s)
    if plan.volume in ("cut", "cut_pause"):
        out, meta = render_cut(a, b, plan, A, B)
    elif not plan.sync:
        out, meta = render_unsynced(a, b, plan)
    else:
        out, meta = render_sync(a, b, plan, lead_bars, tail_bars, stretch, fade_s, verbose)
    meta["plan"] = plan
    meta["gain_db"] = gain_db
    return out, meta


def automix(a, b, overlap_bars=None, lead_bars=4, tail_bars=4, max_gap=0.10, mix_out=None,
            seamless="auto", stretch="auto", fade_s=3.0, eagerness=0.5, volume="auto", eq="auto",
            effect="auto", verbose=True, enter_at=None, show_analysis=False, log=None, verdict=None, note=None,
            normalise=True):
    from songmap import analyse_song, plan_transition, fold_to
    lenA = a.shape[1] / SR
    if seamless == "on":
        print("Seamless mode forced: joining A and B back to back.")
        return join_gapless(a, b), dict(overlap_start=lenA, overlap_len=0.0, bpm=0.0)

    print("Analysing...")
    ga = analyse(a, "A", verbose=False)
    gb = analyse(b, "B", verbose=False)
    A = analyse_song(a, ga, verbose=verbose, label="A")
    B = analyse_song(b, gb, verbose=verbose, label="B")

    if show_analysis:
        print_analysis("A", A)
        print_analysis("B", B)
    if seamless == "auto":
        tA_end = A.tempo_at(A.t1 - 15)
        tB_start = fold_to(B.tempo_at(B.t0 + 15), tA_end)
        flows, why = detect_seamless(a, b, tA_end, tB_start)
        if not flows:
            flows, why2 = detect_soft_flow(A, B, a, b)
            why = why2 if flows else why
        if flows:
            print(f"These tracks already flow into each other ({why}); joining them "
                  f"back to back (silence at the ends trimmed). (--seamless off to force a blend)")
            return join_trimmed(a, b, A, B), dict(overlap_start=A.t1, overlap_len=0.0, bpm=tA_end)
        if verbose:
            print(f"  not a gapless pair: {why}")

    force = {}
    if overlap_bars is not None:
        force["bars"] = overlap_bars
    for k_, v in (("volume", volume), ("eq", eq), ("effect", effect)):
        if v != "auto":
            force[k_] = v.replace("-", "_")
    if mix_out is not None:
        force["exit_t"] = mix_out
    if enter_at is not None:
        force["entry_t"] = enter_at
    plan = plan_transition(A, B, eagerness, max_gap, force, verbose=verbose)
    auto_plan = plan_transition(A, B, eagerness, max_gap, {}) if force else plan

    print(f"Plan: leave A at {plan.exit_t:.1f}s, enter B at {plan.entry_t:.1f}s: {plan.describe()}")
    if verbose:
        print(f"  tempo A {plan.tempo_a:.1f} / B {plan.tempo_b:.1f} BPM ({plan.gap:.1%} apart; "
              f"{'beat-matching' if plan.sync else 'too far apart to beat-match, so no time-stretching'}); "
              f"keys {A.key} -> {B.key}; why: {', '.join(plan.reasons)}")
    out, meta = render_plan(a, b, plan, A, B, lead_bars, tail_bars, stretch, fade_s, verbose, normalise)
    if meta.get("gain_db"):
        print(f"  matched B's level to A: {meta['gain_db']:+.1f} dB at the transition, easing back to natural over 16 s")
    if log:
        write_log(log, A, B, eagerness, max_gap, force, auto_plan, plan, a, b, verdict, note, stretch)
        print(f"Logged this attempt to {log}")
    return out, meta


def main():
    p = argparse.ArgumentParser(description="Automix two tracks: plans where to leave A and enter B, "
                                            "beat-matches when it can, and picks a transition recipe.")
    p.add_argument("track_a", help="outgoing track")
    p.add_argument("track_b", help="incoming track")
    p.add_argument("-o", "--output", default="automix.wav", help="output file (.wav .flac .mp3 .m4a)")
    p.add_argument("--eagerness", type=float, default=0.5, metavar="0..1",
                   help="how far to look for a good seam. 0: let A play out and open B at its start; "
                        "1: free to leave A early and skip B's intro (default 0.5)")
    p.add_argument("--overlap-bars", type=int, default=None, help="force the overlap length in bars (2, 4, 8)")
    p.add_argument("--volume", choices=["auto", "smooth-crossfade", "fade-in-cut-out", "overlap", "cut", "cut-pause"],
                   default="auto", help="volume curve")
    p.add_argument("--eq", choices=["auto", "none", "bass-swap"], default="auto")
    p.add_argument("--effect", choices=["auto", "none", "lowpass-in"], default="auto")
    p.add_argument("--max-gap", type=float, default=0.10,
                   help="largest tempo difference (after half/double-time folding) it will beat-match; "
                        "beyond this the pair is cut / short-faded without any stretching (default 0.10)")
    p.add_argument("--lead-bars", type=int, default=4, help="bars A spends easing to the meeting tempo")
    p.add_argument("--tail-bars", type=int, default=4, help="bars B spends easing back to its own tempo")
    p.add_argument("--mix-out", type=float, default=None, help="force the exit near this time (s) in A")
    p.add_argument("--no-normalise", action="store_true",
                   help="don't turn B up/down to match A's level around the transition")
    p.add_argument("--enter-at", type=float, default=None, help="force the entry near this time (s) in B")
    p.add_argument("--show-analysis", action="store_true",
                   help="print each song's sections, intro/outro and key with bar numbers and times, so you can pick points")
    p.add_argument("--log", metavar="FILE", default=None,
                   help="append one JSON line per run (song analysis, the automatic plan, what was rendered, your verdict)")
    p.add_argument("--verdict", choices=["good", "ok", "bad"], default=None, help="how the transition sounded (goes in the log)")
    p.add_argument("--note", default=None, help="free text for the log, e.g. 'too early', 'wanted the cut at bar 16'")
    p.add_argument("--stretch", choices=["auto", "resample", "timestretch"], default="auto",
                   help="how to change tempo when beat-matching. resample: like a turntable pitch fader, zero "
                        "artifacts, pitch follows tempo (used for gaps up to 1.5%%); timestretch: keeps pitch "
                        "but softens the sound; auto picks by the size of the gap")
    p.add_argument("--fade-seconds", type=float, default=3.0,
                   help="seconds over which processed audio fades in/out of the untouched track (default 3)")
    p.add_argument("--seamless", choices=["auto", "on", "off"], default="auto",
                   help="auto: if the tracks already flow into each other (gapless album / continuous "
                        "mix), join them back to back instead of blending; on: always join; off: never")
    p.add_argument("--preview", type=float, default=None, metavar="SECONDS",
                   help="only write this many seconds either side of the transition")
    args = p.parse_args()

    a, b = load(args.track_a), load(args.track_b)
    out, meta = automix(a, b, args.overlap_bars, args.lead_bars, args.tail_bars, args.max_gap, args.mix_out,
                        args.seamless, args.stretch, args.fade_seconds, args.eagerness,
                        args.volume, args.eq, args.effect, enter_at=args.enter_at,
                        show_analysis=args.show_analysis, log=args.log, verdict=args.verdict, note=args.note,
                        normalise=not args.no_normalise)
    if args.preview:
        s = max(0, int((meta["overlap_start"] - args.preview) * SR))
        e = int((meta["overlap_start"] + meta["overlap_len"] + args.preview) * SR)
        out = out[:, s:e]
    save(args.output, out)
    print(f"Wrote {args.output} ({out.shape[1] / SR:.1f}s)")


if __name__ == "__main__":
    main()
