"""Binaural filters: a built-in spherical-head model and an optional SOFA HRIR set.

Both classes expose  accumulate(u, tau, G) -> (SL, SR)  where
  u   (n,3) unit direction of each arrival in the listener frame
          (x = forward, y = left, z = up)
  tau (n,)  arrival time in seconds (propagation delay, head centre)
  G   (n,K) real per-bin gain of each arrival (distance, wall absorption...)
and SL/SR are the summed complex spectra (K bins) at the left/right ear.
Doing the summation in the frequency domain gives exact fractional delays.
"""
import os
import sys

import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction


class SphericalHRTF:
    """Rigid-sphere approximation.

    * ITD: ray-around-a-sphere (Woodworth-style) delay for each ear.
    * ILD / head shadow: Brown & Duda single pole-zero filter, angle dependent.
    * Pinna: simplified rear high-frequency roll-off and an elevation-dependent
      notch.  This is a generic, non-individual model; load a SOFA file for
      measured HRTFs.
    """
    AMIN, THMIN = 0.1, np.deg2rad(150.0)

    def __init__(self, fs, n_fft, c=343.0, head_radius=0.0875, rear_db=4.0, front_db=0.0):
        self.a, self.c = head_radius, c
        self.rear_db, self.front_db = rear_db, front_db
        self.f = np.fft.rfftfreq(n_fft, 1.0 / fs)
        self.w = 2 * np.pi * self.f
        self.w0 = c / head_radius
        self.name = "built-in spherical head (a=%.1f mm)" % (head_radius * 1e3)

    def _pinna(self, u):
        f = np.maximum(self.f, 1.0)[None, :]
        rear = np.clip(-u[:, 0], 0, 1)[:, None]
        ramp = np.clip(np.log2(f / 2000.0) / 2.0, 0, 1)
        g = 10 ** (-self.rear_db * rear * ramp / 20.0)
        if self.front_db:  # concha-like presence boost around 3 kHz for frontal sources
            front = np.clip(u[:, 0], 0, 1)[:, None]
            g = g * 10 ** (self.front_db * front * np.exp(-0.5 * (np.log2(f / 3200.0) / 0.5) ** 2) / 20.0)
        el = np.arcsin(np.clip(u[:, 2], -1, 1))
        fn = (8000.0 + 3000.0 * np.sin(el))[:, None]
        depth = (0.5 * (0.4 + 0.6 * np.minimum(1.0, np.abs(el) / np.deg2rad(45))))[:, None]
        notch = 1.0 - depth * np.exp(-0.5 * (np.log2(f / fn) / 0.25) ** 2)
        return g * notch

    def accumulate(self, u, tau, G):
        pin = self._pinna(u)
        out = []
        for side in (+1.0, -1.0):  # +1 = left ear, -1 = right ear
            cos_t = np.clip(side * u[:, 1], -1, 1)
            th = np.arccos(cos_t)
            tau_ear = np.where(th <= np.pi / 2, -self.a * cos_t / self.c,
                               self.a * (th - np.pi / 2) / self.c)
            alpha = 1 + self.AMIN / 2 + (1 - self.AMIN / 2) * np.cos(th / self.THMIN * np.pi)
            jw = 1j * self.w[None, :] / (2 * self.w0)
            H = (1 + alpha[:, None] * jw) / (1 + jw)
            ph = np.exp(-1j * self.w[None, :] * (tau + tau_ear)[:, None])
            out.append((G * pin * H * ph).sum(0))
        return out[0], out[1]


def _unit_vectors(pos, typ):
    if typ.lower().startswith("sph"):
        az, el = np.deg2rad(pos[:, 0]), np.deg2rad(pos[:, 1])
        return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    return pos / np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), 1e-9)


def _direction_weights(u):
    """Weights ~ solid angle per measured direction (1 / local density)."""
    cos = np.clip(u @ u.T, -1, 1)
    dens = (cos > np.cos(np.deg2rad(15.0))).sum(1)
    w = 1.0 / dens
    return w / w.sum()


def _band(fs, n_fft, lo=300.0, hi=6000.0):
    f = np.fft.rfftfreq(n_fft, 1.0 / fs)
    return (f >= lo) & (f <= hi)


def builtin_diffuse_power(fs, n_fft):
    """Direction-averaged |H|^2 (300 Hz - 6 kHz) of the built-in model: the level reference."""
    m = SphericalHRTF(fs, n_fft)
    k = np.arange(1000) + 0.5
    z = 1 - 2 * k / 1000
    phi = k * np.pi * (3 - np.sqrt(5))
    u = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)
    band, P = _band(fs, n_fft), []
    for i in range(len(u)):
        L, R = m.accumulate(u[i:i + 1], np.zeros(1), np.ones((1, n_fft // 2 + 1)))
        P.append(0.5 * ((np.abs(L[band]) ** 2).mean() + (np.abs(R[band]) ** 2).mean()))
    return float(np.mean(P))


def read_sofa(path):
    try:
        import h5py
    except ImportError:
        raise SystemExit("reading SOFA files needs h5py:  pip install h5py")
    try:
        with h5py.File(path, "r") as f:
            ir = np.array(f["Data.IR"], dtype=np.float64)
            sr = float(np.array(f["Data.SamplingRate"]).ravel()[0])
            pos = np.array(f["SourcePosition"], dtype=np.float64)
            typ = f["SourcePosition"].attrs.get("Type", b"spherical")
            delay = np.array(f["Data.Delay"], dtype=np.float64) if "Data.Delay" in f else None
    except (OSError, KeyError) as e:
        raise SystemExit("cannot read SOFA file %s: %s" % (path, e))
    typ = typ.decode() if isinstance(typ, bytes) else str(typ)
    if ir.ndim != 3 or ir.shape[1] != 2:
        raise SystemExit("SOFA file must hold 2-receiver HRIRs (M,2,N), got %s" % (ir.shape,))
    M = ir.shape[0]
    d = np.zeros((M, 2))
    if delay is not None:
        try:
            d = np.broadcast_to(delay.reshape(-1, delay.shape[-1]) if delay.ndim > 1 else delay.reshape(1, -1),
                                (M, 2)).copy()
        except ValueError:
            print("warning: unusual Data.Delay shape %s ignored" % (delay.shape,), file=sys.stderr)
    return ir, sr, pos, typ, d


class SofaHRTF:
    """Nearest-neighbour HRIR lookup from a SOFA SimpleFreeFieldHRIR file.

    Bulk delay (onset + Data.Delay, common to both ears) is removed, the
    interaural difference is kept with fractional-sample accuracy, the end of
    each response is tapered, and the overall level is matched to the built-in
    model's diffuse-field level (norm='diffuse') so that the direct sound and
    early reflections stay balanced against the statistical late tail.
    """

    def __init__(self, path, fs, n_fft, norm="diffuse"):
        ir, sr, pos, typ, delay = read_sofa(path)
        u = _unit_vectors(pos, typ)
        self.info = dict(path=path, sr=sr, M=len(u), N=ir.shape[2], typ=typ, pos=pos,
                         delay=delay.copy(), peak=float(np.abs(ir).max()))
        if abs(sr - fs) > 0.5:
            fr = Fraction(fs / sr).limit_denominator(1000)
            ir = resample_poly(ir, fr.numerator, fr.denominator, axis=2)
            delay = delay * fs / sr
        peak = np.abs(ir).max(axis=(1, 2), keepdims=True)
        on = (np.abs(ir) > 0.1 * peak).argmax(axis=2).astype(float)      # (M,2) first significant sample
        total = on + delay                                              # arrival of each ear
        bulk = total.min(axis=1)
        rel = total - bulk[:, None]                                     # interaural difference, samples
        L = min(ir.shape[2], n_fft // 4)
        pad = 8 + int(np.ceil(rel.max()))
        Lf = 1 << int(np.ceil(np.log2(L + pad + 8)))
        seg = np.zeros((len(u), 2, Lf))
        for m in range(len(u)):
            for e in range(2):
                a = int(on[m, e])
                x = ir[m, e, a:a + L]
                seg[m, e, :len(x)] = x
        F = np.fft.rfft(seg, axis=2)
        F *= np.exp(-2j * np.pi * np.fft.rfftfreq(Lf)[None, None, :] * rel[:, :, None])
        out = np.fft.irfft(F, Lf, axis=2)[:, :, :L]
        k = max(L // 5, 1)
        out[:, :, -k:] *= (0.5 * (1 + np.cos(np.linspace(0, np.pi, k))))[None, None, :]
        # level: match the built-in model's direction-averaged power in 300 Hz - 6 kHz
        band = _band(fs, n_fft)
        Hs = np.abs(np.fft.rfft(out, n_fft, axis=2)) ** 2
        w = _direction_weights(u)
        p_sofa = float((w[:, None, None] * Hs[:, :, band].mean(2, keepdims=True)).sum() / 2)
        self.gain_db = 0.0
        if norm == "diffuse":
            g = np.sqrt(builtin_diffuse_power(fs, n_fft) / max(p_sofa, 1e-30))
            out *= g
            self.gain_db = 20 * np.log10(g)
        self.ir, self.u = out, u
        self.n_fft = n_fft
        self.w = 2 * np.pi * np.fft.rfftfreq(n_fft, 1.0 / fs)
        self.name = "SOFA %s (%d directions, nearest neighbour, level %+.1f dB)" % (
            os.path.basename(path), len(u), self.gain_db)

    def accumulate(self, u, tau, G):
        idx = np.empty(len(u), dtype=int)
        for s in range(0, len(u), 2048):
            idx[s:s + 2048] = (u[s:s + 2048] @ self.u.T).argmax(1)
        K = G.shape[1]
        SL = np.zeros(K, complex)
        SR = np.zeros(K, complex)
        for m in np.unique(idx):
            rows = idx == m
            acc = (G[rows] * np.exp(-1j * self.w[None, :] * tau[rows, None])).sum(0)
            H = np.fft.rfft(self.ir[m], n=self.n_fft, axis=1)
            SL += acc * H[0]
            SR += acc * H[1]
        return SL, SR


def describe_sofa(path, fs=48000):
    """Print what is inside a SOFA HRTF file and how this program will treat it."""
    ir, sr, pos, typ, delay = read_sofa(path)
    u = _unit_vectors(pos, typ)
    M, _, N = ir.shape
    pk = np.abs(ir).max(axis=(1, 2), keepdims=True)
    on = (np.abs(ir) > 0.1 * pk).argmax(axis=2).astype(float)
    arrive = on + delay
    itd = (arrive[:, 0] - arrive[:, 1]) / sr * 1e3
    e = (ir ** 2).sum(2)
    cum = np.cumsum(ir ** 2, axis=2)
    late = np.array([1 - cum[m, :, min(N - 1, int(on[m].min() + 0.005 * sr))].sum() / max(cum[m, :, -1].sum(), 1e-30)
                     for m in range(M)])
    el = np.rad2deg(np.arcsin(np.clip(u[:, 2], -1, 1)))
    P = lambda *a: print(*a)
    P("file            %s" % path)
    P("IR array        %d directions x 2 ears x %d taps (%.1f ms) @ %.0f Hz" % (M, N, 1e3 * N / sr, sr))
    P("directions      %s coordinates, elevation %.0f..%.0f deg" % (typ, el.min(), el.max()))
    P("Data.Delay      %s" % ("absent" if not np.any(delay) else "min %.1f max %.1f samples (%.2f..%.2f ms)  <- honoured" % (
        delay.min(), delay.max(), 1e3 * delay.min() / sr, 1e3 * delay.max() / sr)))
    P("IR onset        %.2f .. %.2f ms (median %.2f); bulk delay is removed" % (
        1e3 * on.min(1).min() / sr, 1e3 * on.min(1).max() / sr, 1e3 * np.median(on.min(1)) / sr))
    P("interaural dly  max %.2f ms (a real head gives about 0.6-0.8 ms; ~0 means the ITD was removed)" % np.abs(itd).max())
    P("peak |h|        %.3f" % np.abs(ir).max())
    P("late energy     median %.1f%% of each response lies >5 ms after its onset (>10%% means long ringing/reflections)" % (
        100 * np.median(late)))
    w = _direction_weights(u)
    band = _band(sr, 4096)
    p = float((w[:, None] * (np.abs(np.fft.rfft(ir[:, :, :1024], 4096, axis=2)) ** 2)[:, :, band].mean(2)).sum() / 2)
    P("level vs builtin %+.1f dB diffuse-field (corrected automatically unless --hrtf-norm none)" % (
        10 * np.log10(builtin_diffuse_power(sr, 4096) / max(p, 1e-30))))
    warn = []
    if np.abs(itd).max() < 0.2:
        warn.append("no interaural time difference: this looks like a NoITD file; use the variant with ITD")
    if late.size and np.median(late) > 0.10:
        warn.append("long responses: file may contain measurement-room reflections (use Windowed / FreeFieldComp)")
    if on.min(1).max() / sr > 0.02:
        warn.append("a response starts > 20 ms into the file")
    for wmsg in warn:
        P("WARNING         " + wmsg)
