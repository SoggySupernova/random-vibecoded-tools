"""HRTF comparison demo: a blind front/back test for choosing an HRTF.

For each HRTF (the built-in model first, then each SOFA file) the output has N marker
beeps (N = its number in the list) followed by short noise bursts played from in front
(+-20 deg) or behind (+-160 deg) in random order.  Listen on headphones, write down
F or B for each burst, then compare with the answer key printed afterwards.
"""
import numpy as np
from scipy.signal import oaconvolve

FRONT = (20.0, -20.0)
BACK = (160.0, 200.0)


def _burst(fs, rng, dur=0.3):
    n = int(dur * fs)
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    X /= np.sqrt(np.maximum(f, 50.0) / 50.0)            # pink-ish: broadband but not harsh
    x = np.fft.irfft(X, n)
    x *= 0.1 / np.sqrt(np.mean(x ** 2))
    k = int(0.02 * fs)
    w = np.ones(n)
    w[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    w[-k:] = w[:k][::-1]
    return x * w


def _beeps(fs, count):
    out = []
    t = np.arange(int(0.12 * fs)) / fs
    tone = 0.15 * np.sin(2 * np.pi * 1000 * t) * np.sin(np.pi * t / t[-1]) ** 0.5
    for _ in range(count):
        out += [tone, np.zeros(int(0.15 * fs))]
    return np.concatenate(out)


def make_demo(items, fs, n_bursts=8, seed=3):
    """items: list of (label, hrtf, n_fft).  Returns (audio (N,2) float32, key lines)."""
    parts, key = [], []
    for i, (label, h, n_fft) in enumerate(items):
        rng = np.random.default_rng(seed + i)
        seq = ["F"] * (n_bursts // 2) + ["B"] * (n_bursts - n_bursts // 2)
        rng.shuffle(seq)
        parts.append(np.zeros((int(0.8 * fs), 2)))
        b = _beeps(fs, i + 1)
        parts.append(np.stack([b, b], 1))
        parts.append(np.zeros((int(0.7 * fs), 2)))
        K = n_fft // 2 + 1
        for s in seq:
            az = np.deg2rad(rng.choice(FRONT if s == "F" else BACK))
            u = np.array([[np.cos(az), np.sin(az), 0.0]])
            SL, SR = h.accumulate(u, np.array([0.002]), np.ones((1, K)))
            irl, irr = np.fft.irfft(SL, n_fft), np.fft.irfft(SR, n_fft)
            x = _burst(fs, rng)
            parts.append(_pad(np.stack([oaconvolve(x, irl), oaconvolve(x, irr)], 1), int(0.95 * fs)))
        key.append("%d beep(s): %-40s %s" % (i + 1, label, " ".join(seq)))
    y = np.concatenate(parts, 0)
    y *= 0.8 / max(np.abs(y).max(), 1e-9)
    return y.astype(np.float32), key


def _pad(y, n):
    out = np.zeros((n, 2))
    out[:min(n, len(y))] = y[:n]
    return out
