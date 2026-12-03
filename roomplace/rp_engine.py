"""Room impulse-response synthesis: image-source early reflections (binaural)
plus a decorrelated, band-wise decaying late tail, cross-faded at a mixing time."""
import numpy as np
from rp_materials import BANDS, WALL_NAMES, air_absorption, reverb_stats

EAR_DISTANCE = 0.175  # m, for the diffuse-field interaural coherence


def image_sources(dims, src, lis, rmax, max_order):
    """All shoebox image sources within rmax of the listener.

    Returns pos (n,3) and hits (n,6) = number of reflections off each wall
    in the order [back, front, right, left, floor, ceiling].
    """
    per_axis = []
    for ax in range(3):
        L, s = dims[ax], src[ax]
        nmax = int(np.ceil(rmax / (2 * L))) + 1
        pos, h0, h1 = [], [], []
        for n in range(-nmax, nmax + 1):
            for q in (0, 1):
                pos.append((1 - 2 * q) * s + 2 * n * L)
                h0.append(abs(n - q))
                h1.append(abs(n))
        per_axis.append((np.array(pos), np.array(h0), np.array(h1)))
    (px, ax0, ax1), (py, ay0, ay1), (pz, az0, az1) = per_axis
    gx, gy, gz = np.meshgrid(np.arange(len(px)), np.arange(len(py)), np.arange(len(pz)), indexing="ij")
    gx, gy, gz = gx.ravel(), gy.ravel(), gz.ravel()
    pos = np.stack([px[gx], py[gy], pz[gz]], 1)
    hits = np.stack([ax0[gx], ax1[gx], ay0[gy], ay1[gy], az0[gz], az1[gz]], 1)
    r = np.linalg.norm(pos - lis, axis=1)
    keep = (r <= rmax) & (hits.sum(1) <= max_order)
    return pos[keep], hits[keep]


def _band_interp_matrix(freqs):
    """(7,K) matrix interpolating per-band values onto FFT bins (log-f linear)."""
    lf = np.log2(np.maximum(freqs, BANDS[0]))
    lb = np.log2(BANDS)
    return np.stack([np.interp(lf, lb, np.eye(len(BANDS))[b]) for b in range(len(BANDS))])


class EarlyGeometry:
    """Pose-independent part of the early response for one source.

    Image sources, distances, delays and per-bin gains are computed once;
    render(yaw) then only redoes the direction-dependent HRTF step, which is
    what changes when the listener turns their head.
    """

    def __init__(self, room, src, lis, hrtf, fs, c, t_mix, fade, n_fft, m_air, max_order, direct_db=0.0):
        alpha6 = room["alpha"]
        pos, hits = image_sources(room["dims"], src, lis, c * t_mix, max_order)
        d = pos - lis
        r = np.maximum(np.linalg.norm(d, axis=1), 0.2)
        tau = r / c
        # smooth fade-out of the image set into the stochastic tail
        ramp = np.clip((tau - (t_mix - fade)) / fade, 0, 1)
        w_e = np.cos(0.5 * np.pi * ramp)
        log_refl = 0.5 * hits @ np.log(np.maximum(1.0 - alpha6, 1e-6))        # (n,7)
        gain = np.exp(log_refl - 0.5 * np.outer(r, m_air)) / r[:, None] * w_e[:, None]
        direct = (hits.sum(1) == 0)
        gain[direct] *= 10 ** (direct_db / 20.0)
        W = _band_interp_matrix(np.fft.rfftfreq(n_fft, 1.0 / fs))
        self.d, self.r, self.tau, self.gain_bins = d, r, tau, gain @ W
        self.hrtf, self.n_fft = hrtf, n_fft

    def render(self, yaw, pitch=0.0):
        """Binaural early response (left, right, n_images) for a head facing `yaw` rad
        (CCW from +x) and looking `pitch` rad above the horizon (no roll)."""
        cy, sy, ce, se = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        fwd = np.array([cy * ce, sy * ce, se])
        left = np.array([-sy, cy, 0.0])
        up = np.array([-cy * se, -sy * se, ce])
        u = np.stack([self.d @ fwd, self.d @ left, self.d @ up], 1) / self.r[:, None]
        SL = np.zeros(self.n_fft // 2 + 1, complex)
        SR = np.zeros_like(SL)
        for s in range(0, len(self.r), 256):
            sl = slice(s, s + 256)
            a, b = self.hrtf.accumulate(u[sl], self.tau[sl], self.gain_bins[sl])
            SL += a
            SR += b
        return np.fft.irfft(SL, self.n_fft), np.fft.irfft(SR, self.n_fft), len(self.r)


def early_response(room, src, lis, yaw, hrtf, fs, c, t_mix, fade, n_fft, m_air, max_order, direct_db=0.0):
    return EarlyGeometry(room, src, lis, hrtf, fs, c, t_mix, fade, n_fft, m_air,
                         max_order, direct_db).render(yaw)


def _band_weights(freqs):
    """sqrt-of-triangular partition of unity over octave bands: sum(w^2) = 1."""
    lf = np.log2(np.maximum(freqs, BANDS[0] / 2))
    lb = np.log2(BANDS)
    tri = np.stack([np.interp(lf, lb, np.eye(len(BANDS))[b]) for b in range(len(BANDS))])
    tri[0, freqs < BANDS[0]] = 1.0
    tri[-1, freqs > BANDS[-1]] = 1.0
    tri /= tri.sum(0, keepdims=True)
    return np.sqrt(tri)


def late_tail(rt, e_rev, fs, n, t_mix, fade, c, rng, n_src, src_coh, reverb_db):
    """Return (n_src, 2, n) decorrelated diffuse tails with per-band RT60."""
    t = np.arange(n) / fs
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    wb = _band_weights(freqs)
    onset = np.sin(0.5 * np.pi * np.clip((t - (t_mix - fade)) / fade, 0, 1))
    scale = 10 ** (reverb_db / 20.0)

    def noise():
        return np.fft.rfft(rng.standard_normal(n))

    base = (noise(), noise())  # noise shared between sources (stream A, stream B)
    out = np.zeros((n_src, 2, n))
    for s in range(n_src):
        own = (noise(), noise())
        for b, fc in enumerate(BANDS):
            gam = np.sinc(2 * fc * EAR_DISTANCE / c)  # diffuse-field coherence
            env = (np.sqrt(e_rev[b] * 13.8 / rt[b] / fs) * np.exp(-6.91 * t / rt[b])
                   * onset * scale)
            k = np.sqrt(1 - src_coh ** 2)
            x1 = np.fft.irfft((src_coh * base[0] + k * own[0]) * wb[b], n)
            x2 = np.fft.irfft((src_coh * base[1] + k * own[1]) * wb[b], n)
            out[s, 0] += x1 * env
            out[s, 1] += (gam * x1 + np.sqrt(max(1 - gam ** 2, 0.0)) * x2) * env
    return out


def prepare_static(room, n_src, fs, opt):
    """Yaw-independent late tails (n_src, 2, n), stats dict and early FFT size."""
    rt, e_rev, r_c = reverb_stats(room["dims"], room["alpha"], opt["rt_model"], opt["m_air"])
    t_mix, fade = opt["t_mix"], opt["fade"]
    n_fft = 1 << int(np.ceil(np.log2((t_mix + 0.04) * fs)))
    total_t = min(opt["max_ir"], max(1.1 * rt.max(), t_mix + 0.1))
    n_tail = int(total_t * fs)
    rng = np.random.default_rng(opt["seed"])
    tail = late_tail(rt, e_rev, fs, n_tail, t_mix, fade, opt["c"], rng,
                     n_src, opt["src_coh"], opt["reverb_db"])
    stats = dict(rt=rt, e_rev=e_rev, r_c=r_c, t_mix=t_mix, length=max(n_tail, n_fft) / fs)
    return tail, stats, n_fft


def build_ir(room, sources, lis, yaw, hrtf, fs, opt):
    """Binaural IR set, shape (n_src, 2, length)."""
    tail, stats, n_fft = prepare_static(room, len(sources), fs, opt)
    n_tail = tail.shape[2]
    ir = np.zeros((len(sources), 2, max(n_tail, n_fft)))
    ir[:, :, :n_tail] = tail
    n_img = 0
    for i, s in enumerate(sources):
        el, er, n = early_response(room, s, lis, yaw, hrtf, fs, opt["c"], opt["t_mix"], opt["fade"],
                                   n_fft, opt["m_air"], opt["max_order"], opt["direct_db"])
        ir[i, 0, :n_fft] += el
        ir[i, 1, :n_fft] += er
        n_img += n
    stats["n_images"] = n_img
    return ir, stats
