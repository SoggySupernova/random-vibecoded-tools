#!/usr/bin/env python3
"""
panconv.py - convert stereo audio between amplitude-based and time-based panning,
and detect which kind of panning a file uses.

Amplitude panning (intensity / ILD): the source is placed by making one channel
louder than the other.  No delay between channels.
Time panning (ITD / Haas-style): the source is placed by delaying one channel
relative to the other.  Both channels have the same level.

Sign convention
    pan = -1 .. 0 .. +1   (hard left .. centre .. hard right)
    Right channel delayed relative to left  ->  source is on the LEFT  (pan < 0)
    Left channel delayed relative to right  ->  source is on the RIGHT (pan > 0)

Pan law (amplitude): constant power, normalised so centre = unity gain per channel
    theta = (pan + 1) * pi / 4
    gL = sqrt(2) * cos(theta),  gR = sqrt(2) * sin(theta)

Pan -> delay (time): linear, |pan| = 1 corresponds to --max-delay-ms.

Two analysis/conversion modes
  global     One pan position for the whole file.  Best for a single source (or
             a group of sources sharing one position).
  per-bin    (--multi) The pan is estimated separately for every time-frequency
             bin (STFT), so sources panned to different places each get their
             own position/delay.  Used automatically when the channels are not
             well correlated (a typical multi-source mix).  Pan is smoothed over
             a small time-frequency neighbourhood, and bins that are diffuse
             (reverb, stereo widening, out-of-phase) are left unchanged unless
             --diffuse convert is given.  Sources that overlap heavily in time
             AND frequency can't be separated and get blended.

Usage
    python panconv.py song.wav --detect
    python panconv.py song.wav --to time      -o song_time.wav
    python panconv.py song.wav --to amplitude -o song_amp.wav
    python panconv.py song.wav --to auto               # flip whatever it detects
    python panconv.py song.wav --to time --multi on     # force per-bin mode
    python panconv.py song.wav --to time --pan 0.6      # override the estimated pan

Requires: numpy, soundfile
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf

SEARCH_MS = 3.0          # lag search range for ITD detection (+/- ms)
ILD_THRESH_DB = 1.0      # |level difference| above this counts as amplitude panning
ITD_THRESH_MS = 0.06     # |delay| above this counts as time panning (~3 samples @ 48k)
MIN_CORR = 0.30          # below this the channels are too decorrelated to judge
MULTI_CORR = 0.80        # below this the file is treated as multi-source (per-bin mode)
SILENCE_DB = -60.0       # windows quieter than this (dBFS RMS) are skipped

N_FFT = 2048             # STFT size for per-bin mode
HOP = N_FFT // 4         # 75 % overlap (sqrt-Hann analysis + synthesis, sum = 2)
BIN_ILD_DB = 3.0         # per-bin level difference that counts as "level-panned"
BIN_PHASE_AMP = 0.5      # rad: per-bin phase difference below this = "in phase"
BIN_PHASE_CTR = 0.3      # rad: equal-level bins below this phase diff = centred
SMOOTH_T = 5             # frames   } neighbourhood for pan / coherence estimates
SMOOTH_F = 5             # bins     } in per-bin conversion (odd numbers)
COH_LO, COH_HI = 0.45, 0.85   # in-phase coherence range mapped to 0..1 conversion weight
DOM_LO_DB, DOM_HI_DB = 10.0, 20.0   # smoothed L/R level gap that makes a bin "single-channel
                                    # dominated" (hard-panned): weight ramps 0..1 over this range


# --------------------------------------------------------------------------- #
# DSP helpers
# --------------------------------------------------------------------------- #
def _next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


def frac_shift(x, delay):
    """Delay x by `delay` samples (fractional ok, negative = advance).
    Output has the same length as x. FFT-based, so it is a band-limited shift."""
    if abs(delay) < 1e-9:
        return x.copy()
    n = len(x)
    nfft = _next_pow2(n + int(np.ceil(abs(delay))) + 64)
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft)  # cycles/sample
    X *= np.exp(-2j * np.pi * f * delay)
    return np.fft.irfft(X, nfft)[:n]


def rms(x):
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def estimate_lag(l, r, sr, search_ms=SEARCH_MS):
    """Return (lag_samples, corr). lag > 0 means R lags (is later than) L."""
    n = len(l)
    nfft = _next_pow2(2 * n)
    L = np.fft.rfft(l, nfft)
    R = np.fft.rfft(r, nfft)
    cc = np.fft.irfft(R * np.conj(L), nfft)
    maxlag = int(search_ms * 1e-3 * sr) + 1
    lags = np.arange(-maxlag, maxlag + 1)
    vals = cc[lags % nfft]
    norm = np.sqrt(np.sum(l * l) * np.sum(r * r))
    if norm <= 0:
        return 0.0, 0.0
    i = int(np.argmax(vals))
    off = 0.0
    if 0 < i < len(vals) - 1:                       # parabolic sub-sample refinement
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]
        d = y0 - 2 * y1 + y2
        if d != 0:
            off = 0.5 * (y0 - y2) / d
    return float(lags[i] + off), float(vals[i] / norm)


def pan_from_level(l, r):
    """Pan position (-1..1) from RMS ratio, inverse of the constant-power law."""
    rl, rr = rms(l), rms(r)
    if rl == 0 and rr == 0:
        return 0.0
    theta = np.arctan2(rr, rl)
    return float(4 * theta / np.pi - 1)


def gains_for_pan(pan):
    theta = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.sqrt(2) * np.cos(theta), np.sqrt(2) * np.sin(theta)


# --------------------------------------------------------------------------- #
# STFT machinery (per-bin mode)
# --------------------------------------------------------------------------- #
def _window():
    return np.sqrt(np.hanning(N_FFT + 1)[:-1])      # periodic sqrt-Hann


def _padded(x):
    return np.concatenate([np.zeros(N_FFT), x, np.zeros(2 * N_FFT)])


def _blocks(l, r, block=1024, ctx=0):
    """Yield (b0, b1, lo, L, R, total_len): STFT blocks (frames x bins) without holding
    the whole spectrogram in memory.  Frames b0..b1 are the block proper; the arrays
    also hold `ctx` extra frames on either side (from frame `lo`) for smoothing."""
    xl, xr = _padded(l), _padded(r)
    w = _window()
    nfr = 1 + (len(xl) - N_FFT) // HOP
    for b0 in range(0, nfr, block):
        b1 = min(nfr, b0 + block)
        lo, hi = max(0, b0 - ctx), min(nfr, b1 + ctx)
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(lo, hi)[:, None]
        yield b0, b1, lo, np.fft.rfft(xl[idx] * w, axis=1), np.fft.rfft(xr[idx] * w, axis=1), len(xl)


def stft_process(l, r, fn, ctx=0):
    """Apply fn(L, R) -> (L2, R2) to every STFT block (incl. ctx context frames) and
    overlap-add the result."""
    n = len(l)
    w = _window()
    out = None
    for b0, b1, lo, L, R, total in _blocks(l, r, ctx=ctx):
        if out is None:
            out = np.zeros((2, total))
        L2, R2 = fn(L, R)
        a, b = b0 - lo, b1 - lo
        fl = np.fft.irfft(L2[a:b], N_FFT, axis=1) * w
        fr = np.fft.irfft(R2[a:b], N_FFT, axis=1) * w
        for k in range(fl.shape[0]):
            s = HOP * (b0 + k)
            out[0, s:s + N_FFT] += fl[k]
            out[1, s:s + N_FFT] += fr[k]
    out /= 2.0
    return out[:, N_FFT:N_FFT + n].T


def _box(p, nt, nf):
    """Box-filter a (frames x bins) array (real or complex); sizes must be odd.
    Edges are replicated."""
    for axis, n in ((0, nt), (1, nf)):
        if n <= 1:
            continue
        h = n // 2
        pad = [(0, 0), (0, 0)]
        pad[axis] = (h, h)
        c = np.cumsum(np.pad(p, pad, mode="edge"), axis=axis)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        m = c.shape[axis] - n
        p = (np.take(c, range(n, n + m), axis=axis) - np.take(c, range(0, m), axis=axis)) / n
    return p


def bin_stats(l, r):
    """Energy-weighted breakdown of what the individual time-frequency bins look like."""
    acc = dict(amp=0.0, time=0.0, centre=0.0, other=0.0)
    hist = np.zeros(5)
    edges = [-0.6, -0.2, 0.2, 0.6]
    eps = 1e-30
    h = SMOOTH_T // 2
    for b0, b1, lo, L, R, _t in _blocks(l, r, ctx=h):
        a, b = b0 - lo, b1 - lo
        pl, pr = np.abs(L) ** 2, np.abs(R) ** 2
        ps = _box(pl, SMOOTH_T, SMOOTH_F)[a:b]          # smoothed powers (for dominance + pan)
        qs = _box(pr, SMOOTH_T, SMOOTH_F)[a:b]
        pl, pr = pl[a:b], pr[a:b]
        e = pl + pr
        ild = np.abs(10 * np.log10((pr + eps) / (pl + eps)))
        dphi = np.abs(np.angle(R[a:b] * np.conj(L[a:b])))
        # One channel far louder than the other (e.g. hard-panned): the weak channel is just
        # noise, so phase/coherence tells us nothing.  That is level panning by definition.
        dominant = np.abs(10 * np.log10((qs + eps) / (ps + eps))) >= DOM_LO_DB
        amp = dominant | ((ild >= BIN_ILD_DB) & (dphi < BIN_PHASE_AMP))
        eq = (ild < BIN_ILD_DB) & ~amp
        centre = eq & (dphi < BIN_PHASE_CTR)
        time = eq & ~centre
        other = ~(amp | centre | time)
        for k, m in (("amp", amp), ("time", time), ("centre", centre), ("other", other)):
            acc[k] += float(e[m].sum())
        theta = np.arctan2(np.sqrt(qs), np.sqrt(ps))
        pan = 4 * theta / np.pi - 1
        bucket = np.digitize(pan[amp], edges)
        hist += np.bincount(bucket, weights=e[amp], minlength=5)
    tot = sum(acc.values())
    if tot <= 0:
        return None
    res = {k: v / tot for k, v in acc.items()}
    res["hist"] = hist / max(hist.sum(), 1e-30)
    return res


def amplitude_to_time_bins(data, sr, max_delay_ms, diffuse="keep"):
    """Per-bin amplitude -> time conversion for multi-source material.

    Pan is estimated from power spectra smoothed over SMOOTH_T frames x SMOOTH_F bins,
    so it follows sources instead of jittering with per-bin noise.  The same
    neighbourhood gives an in-phase coherence measure (Re of the smoothed cross-spectrum
    over the geometric mean power).  Where coherence is low the content is diffuse
    (reverb, widening, out-of-phase) and has no meaningful pan; with diffuse='keep'
    those bins are passed through unchanged, 'convert' converts them anyway.
    Bins where one channel is far louder than the other (hard-panned material) are
    always converted, since coherence is meaningless when one channel is silent."""
    f = np.fft.rfftfreq(N_FFT)[None, :]             # cycles/sample
    max_d = max_delay_ms * 1e-3 * sr

    def fn(L, R):
        P = _box(np.abs(L) ** 2, SMOOTH_T, SMOOTH_F)
        Q = _box(np.abs(R) ** 2, SMOOTH_T, SMOOTH_F)
        theta = np.arctan2(np.sqrt(Q), np.sqrt(P))
        pan = 4 * theta / np.pi - 1
        gl, gr = np.sqrt(2) * np.cos(theta), np.sqrt(2) * np.sin(theta)
        S = (gl * L + gr * R) / 2.0                 # recovered source (g_l^2+g_r^2 = 2)
        far = S * np.exp(-2j * np.pi * f * (np.abs(pan) * max_d))
        right_louder = pan > 0                      # source on right -> delay the LEFT channel
        cl, cr = np.where(right_louder, far, S), np.where(right_louder, S, far)
        if diffuse == "convert":
            return cl, cr
        X = _box(L * np.conj(R), SMOOTH_T, SMOOTH_F)
        coh = np.clip(X.real / np.sqrt(P * Q + 1e-30), 0.0, 1.0)
        c_coh = np.clip((coh - COH_LO) / (COH_HI - COH_LO), 0.0, 1.0)
        # Coherence can't be measured when one channel is (nearly) silent, e.g. a hard pan:
        # the weak channel is only noise.  A big level gap means unambiguous level panning.
        gap_db = np.abs(10 * np.log10((Q + 1e-30) / (P + 1e-30)))
        c_dom = np.clip((gap_db - DOM_LO_DB) / (DOM_HI_DB - DOM_LO_DB), 0.0, 1.0)
        c = np.maximum(c_coh, c_dom)
        return c * cl + (1 - c) * L, c * cr + (1 - c) * R

    return stft_process(data[:, 0], data[:, 1], fn, ctx=SMOOTH_T // 2)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def classify(ild_db, lag_ms, corr):
    if corr < MIN_CORR:
        return "decorrelated"
    amp = abs(ild_db) >= ILD_THRESH_DB
    tim = abs(lag_ms) >= ITD_THRESH_MS
    if amp and tim:
        return "both"
    if amp:
        return "amplitude"
    if tim:
        return "time"
    return "centered"


def measure(l, r, sr):
    rl, rr = rms(l), rms(r)
    if rl == 0 and rr == 0:
        return None
    if rl == 0 or rr == 0:
        ild = np.sign(rr - rl) * 99.0       # one channel silent = hard pan
    else:
        ild = 20 * np.log10(rr / rl)
    lag, corr = estimate_lag(l, r, sr)
    lag_ms = lag / sr * 1000
    return dict(ild_db=float(ild), lag_ms=float(lag_ms), corr=corr)


def detect(data, sr, window_s=1.0, max_delay_ms=1.0, verbose=True):
    """Returns (kind, global_measurements, bin_stats)."""
    l, r = data[:, 0], data[:, 1]
    g = measure(l, r, sr)
    if g is None:
        print("Input is silent; nothing to detect.")
        return "silent", None, None
    kind = classify(g["ild_db"], g["lag_ms"], g["corr"])

    # per-bin look at what the individual frequency bins are doing
    bs = bin_stats(l, r)
    if g["corr"] < MULTI_CORR and bs:
        if bs["amp"] >= 0.4 and bs["amp"] > bs["time"]:
            kind = "multi_amplitude"
        elif bs["time"] >= 0.4 and bs["time"] > bs["amp"]:
            kind = "multi_time"

    # windowed pass, to see whether the verdict is consistent through the file
    win = int(window_s * sr)
    tallies = {}
    for s in range(0, max(len(l) - win // 2, 1), win):
        a, b = l[s:s + win], r[s:s + win]
        if len(a) < win // 2:
            break
        lvl = 20 * np.log10(max(rms(np.stack([a, b])), 1e-12))
        if lvl < SILENCE_DB:
            continue
        m = measure(a, b, sr)
        if m:
            k = classify(m["ild_db"], m["lag_ms"], m["corr"])
            tallies[k] = tallies.get(k, 0) + 1
    total = sum(tallies.values())

    if verbose:
        pan_a = pan_from_level(l, r)
        pan_t = float(-np.clip(g["lag_ms"] / max_delay_ms, -1, 1))
        side = lambda v: "left" if v < -0.02 else "right" if v > 0.02 else "centre"
        print(f"Sample rate     : {sr} Hz,  duration {len(l) / sr:.2f} s")
        print(f"Level difference: {g['ild_db']:+.2f} dB   (R relative to L, whole file)")
        print(f"Inter-ch. delay : {g['lag_ms']:+.3f} ms   (positive = R later than L, whole file)")
        print(f"Peak correlation: {g['corr']:.2f}")
        if bs:
            print(f"Per-bin energy  : level-panned & in phase {bs['amp'] * 100:.0f}%, "
                  f"equal level but phase-offset {bs['time'] * 100:.0f}%, "
                  f"centred {bs['centre'] * 100:.0f}%, other/diffuse {bs['other'] * 100:.0f}%")
            if bs["amp"] > 0.05:
                h = bs["hist"] * 100
                print(f"Level-panned energy by position: hard L {h[0]:.0f}%, L {h[1]:.0f}%, "
                      f"centre {h[2]:.0f}%, R {h[3]:.0f}%, hard R {h[4]:.0f}%")
            if bs["other"] > 0.3:
                print("Note            : much of the energy is diffuse (reverb, stereo widening or "
                      "out-of-phase content). It has no meaningful pan, so conversion leaves it "
                      "unchanged by default (--diffuse keep).")
        print()
        verdicts = {
            "amplitude": f"AMPLITUDE-based panning, source {side(pan_a)} (pan {pan_a:+.2f})",
            "time": f"TIME-based panning, source {side(pan_t)} "
                    f"(pan {pan_t:+.2f} at max delay {max_delay_ms} ms)",
            "both": f"BOTH level and time differences present "
                    f"(level pan {pan_a:+.2f}, time pan {pan_t:+.2f})",
            "centered": "No panning detected: channels are level- and time-aligned (centred/mono-like)",
            "decorrelated": "Channels are too decorrelated to judge (wide stereo / diffuse content)",
            "multi_amplitude": "AMPLITUDE-based panning of MULTIPLE sources (different positions, "
                               "so no single global pan applies)",
            "multi_time": "TIME-based panning of MULTIPLE sources (different delays, "
                          "so no single global delay applies)",
        }
        print("Verdict         :", verdicts[kind])
        if total:
            parts = ", ".join(f"{k} {v}/{total}" for k, v in sorted(tallies.items(), key=lambda kv: -kv[1]))
            print(f"Per-{window_s:g}s windows: {parts}")
            if not kind.startswith("multi") and tallies.get(kind, 0) < 0.7 * total:
                print("Note            : windows disagree; panning varies over time, so a single "
                      "global conversion is only approximate.")
    return kind, g, bs


# --------------------------------------------------------------------------- #
# Conversion (global mode)
# --------------------------------------------------------------------------- #
def amplitude_to_time(data, sr, max_delay_ms, pan=None):
    """Level difference -> inter-channel delay."""
    l, r = data[:, 0], data[:, 1]
    if pan is None:
        pan = pan_from_level(l, r)
    gl, gr = gains_for_pan(pan)
    # Recover the underlying source (least-squares estimate; g_l^2 + g_r^2 = 2)
    m = (gl * l + gr * r) / (gl * gl + gr * gr)
    d = abs(pan) * max_delay_ms * 1e-3 * sr             # delay in samples
    near, far = m, frac_shift(m, d)
    # pan > 0: source right, so the LEFT channel is the delayed one
    out = np.stack([far, near], axis=1) if pan > 0 else np.stack([near, far], axis=1)
    return out, pan, d / sr * 1000


def time_to_amplitude(data, sr, max_delay_ms, pan=None):
    """Inter-channel delay -> level difference."""
    l, r = data[:, 0], data[:, 1]
    lag, _ = estimate_lag(l, r, sr)                     # lag > 0: R later
    if pan is None:
        pan = float(-np.clip(lag / sr * 1000 / max_delay_ms, -1, 1))
    # Remove the delay by advancing the later channel
    if lag > 0:
        r = frac_shift(r, -lag)
    elif lag < 0:
        l = frac_shift(l, lag)                          # lag<0 -> advance L by |lag|
    gl, gr = gains_for_pan(pan)
    out = np.stack([l * gl, r * gr], axis=1)
    return out, pan, lag / sr * 1000


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
AMP_KINDS = {"amplitude", "multi_amplitude"}
TIME_KINDS = {"time", "multi_time"}


def default_out(path, tag):
    base, ext = os.path.splitext(path)
    return f"{base}_{tag}{ext or '.wav'}"


def main():
    ap = argparse.ArgumentParser(
        description="Convert stereo audio between amplitude-based and time-based panning, or detect which is used.")
    ap.add_argument("input", help="input audio file (wav, flac, ogg, aiff, ...)")
    ap.add_argument("-o", "--output", help="output file (default: <input>_time / _amp)")
    ap.add_argument("--detect", action="store_true",
                    help="analyse the file and report its panning type (no output file unless --to is also given)")
    ap.add_argument("--to", choices=["time", "amplitude", "auto"],
                    help="target panning type; 'auto' flips whatever is detected")
    ap.add_argument("--multi", choices=["auto", "on", "off"], default="auto",
                    help="per-frequency-bin mode for mixes with several differently-panned sources "
                         "(amplitude -> time only). auto = use it when channels are poorly correlated")
    ap.add_argument("--diffuse", choices=["keep", "convert"], default="keep",
                    help="per-bin mode: what to do with diffuse/incoherent content that has no "
                         "meaningful pan. keep = leave it unchanged (default, avoids jumbled "
                         "artifacts), convert = convert it anyway")
    ap.add_argument("--max-delay-ms", type=float, default=1.0,
                    help="delay that corresponds to a hard pan (default 1.0 ms; natural ITD max is ~0.7 ms)")
    ap.add_argument("--pan", type=float,
                    help="override the estimated pan position (-1 left .. +1 right); forces global mode")
    ap.add_argument("--force", action="store_true",
                    help="convert even if the file already appears to use the target panning type")
    args = ap.parse_args()

    if not args.detect and not args.to:
        ap.error("nothing to do: give --detect and/or --to {time,amplitude,auto}")
    if args.pan is not None and not -1 <= args.pan <= 1:
        ap.error("--pan must be between -1 and 1")
    if args.max_delay_ms <= 0:
        ap.error("--max-delay-ms must be positive")

    try:
        info = sf.info(args.input)
        data, sr = sf.read(args.input, dtype="float64", always_2d=True)
    except Exception as e:
        sys.exit(f"Could not read '{args.input}': {e}")
    if data.shape[1] != 2:
        sys.exit(f"Need a stereo file; this one has {data.shape[1]} channel(s).")

    kind, g, _bs = detect(data, sr, max_delay_ms=args.max_delay_ms, verbose=args.detect)
    if not args.to:
        return
    if kind == "silent":
        sys.exit("Input is silent.")
    if not args.detect:
        print(f"Detected: {kind.replace('_', ' ')}")

    target = args.to
    if target == "auto":
        if kind in AMP_KINDS:
            target = "time"
        elif kind in TIME_KINDS:
            target = "amplitude"
        else:
            sys.exit(f"Auto mode needs a clear detection result (got '{kind}'). Use --to time/amplitude.")

    already = AMP_KINDS if target == "amplitude" else TIME_KINDS
    if kind in already and not args.force:
        print(f"\nFile already uses {target}-based panning; nothing to convert (use --force to override).")
        return
    if kind == "both" and not args.force:
        print("\nWarning: file has both level and time differences; the conversion uses only the "
              f"{'level' if target == 'time' else 'delay'} cue and discards the other.")

    if target == "time":
        use_bins = (args.pan is None and
                    (args.multi == "on" or (args.multi == "auto" and g["corr"] < MULTI_CORR)))
        if use_bins:
            out = amplitude_to_time_bins(data, sr, args.max_delay_ms, args.diffuse)
            msg = (f"amplitude -> time (per-bin): pan estimated per frequency bin and frame; "
                   f"delays up to {args.max_delay_ms:g} ms applied to the far channel of each component; "
                   f"diffuse content {'left unchanged' if args.diffuse == 'keep' else 'converted too'}")
        else:
            out, pan, d_ms = amplitude_to_time(data, sr, args.max_delay_ms, args.pan)
            msg = (f"amplitude -> time (global): pan {pan:+.2f}, applied {d_ms:.3f} ms delay "
                   f"to the {'left' if pan > 0 else 'right'} channel")
        tag = "time"
    else:
        if kind in ("multi_time", "decorrelated") or g["corr"] < MULTI_CORR:
            print("\nWarning: channels are poorly correlated (several sources and/or diffuse content). "
                  "time -> amplitude uses one global delay, so the result will be approximate.")
        out, pan, d_ms = time_to_amplitude(data, sr, args.max_delay_ms, args.pan)
        gl, gr = gains_for_pan(pan)
        msg = (f"time -> amplitude: measured delay {d_ms:+.3f} ms -> pan {pan:+.2f}, "
               f"gains L {20 * np.log10(max(gl, 1e-9)):+.1f} dB / R {20 * np.log10(max(gr, 1e-9)):+.1f} dB")
        tag = "amp"

    peak = float(np.max(np.abs(out)))
    if peak > 0.999 and not info.subtype.startswith("FLOAT") and not info.subtype.startswith("DOUBLE"):
        out *= 0.999 / peak
        msg += f"\n(peak would clip; scaled by {20 * np.log10(0.999 / peak):.1f} dB)"

    out_path = args.output or default_out(args.input, tag)
    same_fmt = os.path.splitext(out_path)[1].lower() == os.path.splitext(args.input)[1].lower()
    try:
        sf.write(out_path, out, sr, subtype=info.subtype if same_fmt else None)
    except Exception:
        sf.write(out_path, out, sr)
    print("\n" + msg)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
