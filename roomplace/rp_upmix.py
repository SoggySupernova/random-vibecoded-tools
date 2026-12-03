"""Stereo -> surround upmix for spreading a recording around the listener.

Frequency-domain method in the spirit of Avendano & Jot (2004):
  * inter-channel coherence per time-frequency bin splits each channel into a
    DIRECT part (what the two channels share: panned, phantom-centre content)
    and an AMBIENT part (what differs: reverb tails, wide / decorrelated content);
  * a centre signal is extracted where both channels have equal level and are
    coherent (typically vocals, solo instruments);
  * ambience is sent to side / rear virtual speakers, passed through random-phase
    all-pass decorrelators so the surrounds are not mere copies of the fronts.
Each output channel is meant to be rendered as a virtual speaker at the azimuth
given in LAYOUTS (degrees relative to the listener's facing, positive = left).
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import istft, oaconvolve, stft

LAYOUTS = {
    "surround5": dict(names=["L", "R", "C", "Ls", "Rs"], az=[30, -30, 0, 110, -110]),
    "surround7": dict(names=["L", "R", "C", "Lside", "Rside", "Lrear", "Rrear"],
                      az=[30, -30, 0, 90, -90, 145, -145]),
}


def _decorrelate(x, seed, n=1024):
    """Random-phase all-pass FIR (flat magnitude): decorrelates without colouring."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(-np.pi, np.pi, n // 2 + 1)
    ph[0] = ph[-1] = 0.0
    h = np.fft.irfft(np.exp(1j * ph), n)
    return oaconvolve(x, h)[:len(x)]


def upmix(x, fs, layout="surround5", amount=1.0, seed=7, nperseg=2048, smooth_frames=9):
    """x (N,2) -> (N,S) float32.  amount 0 = fronts only, 1 = full surround."""
    if layout not in LAYOUTS:
        raise ValueError("unknown layout %s" % layout)
    amount = float(np.clip(amount, 0.0, 1.0))
    L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    n = len(L)
    kw = dict(fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg * 3 // 4)
    _, _, XL = stft(L, **kw)
    _, _, XR = stft(R, **kw)
    sm = lambda a: uniform_filter1d(a, smooth_frames, axis=1, mode="nearest")
    pLL, pRR = sm(np.abs(XL) ** 2), sm(np.abs(XR) ** 2)
    cross = XL * np.conj(XR)
    pLR = sm(cross.real) + 1j * sm(cross.imag)
    eps = 1e-12
    coh = np.clip(np.abs(pLR) / np.sqrt(pLL * pRR + eps), 0.0, 1.0)
    # hard-panned content has undefined coherence but is clearly 'direct': keep it in front
    unbal = 1.0 - np.sqrt(np.minimum(pLL, pRR) / (np.maximum(pLL, pRR) + eps))
    m_d = np.maximum(coh ** 1.5, unbal ** 2)            # direct mask
    m_a = np.sqrt(np.clip(1.0 - m_d ** 2, 0.0, 1.0))    # ambient mask (m_d^2 + m_a^2 = 1)
    DL, DR, AL, AR = XL * m_d, XR * m_d, XL * m_a, XR * m_a

    lvl = np.minimum(np.abs(XL), np.abs(XR)) / (np.maximum(np.abs(XL), np.abs(XR)) + eps)
    c = np.clip(m_d * lvl ** 2, 0.0, 1.0)               # centre-ness
    XC = c * (DL + DR) / np.sqrt(2.0)
    g_f = np.sqrt(1.0 - 0.75 * amount)                  # ambience kept in the front pair
    g_r = np.sqrt(0.75 * amount)                        # ambience sent to the surrounds
    FL = DL * np.sqrt(1.0 - c ** 2) + g_f * AL
    FR = DR * np.sqrt(1.0 - c ** 2) + g_f * AR

    inv = lambda X: istft(X, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg * 3 // 4)[1][:n]
    fl, fr, cc, al, ar = inv(FL), inv(FR), inv(XC), inv(AL), inv(AR)
    pad = lambda v: np.pad(v, (0, max(0, n - len(v))))[:n]
    fl, fr, cc, al, ar = map(pad, (fl, fr, cc, al, ar))
    if layout == "surround5":
        out = [fl, fr, cc, g_r * _decorrelate(al, seed), g_r * _decorrelate(ar, seed + 1)]
    else:
        k = np.sqrt(0.5) * g_r
        out = [fl, fr, cc, k * _decorrelate(al, seed), k * _decorrelate(ar, seed + 1),
               k * _decorrelate(al, seed + 2), k * _decorrelate(ar, seed + 3)]
    return np.stack(out, 1).astype(np.float32)


def speaker_positions(layout, lis, base_yaw, radius, height, dims, margin=0.3):
    """Virtual speaker positions on a circle around the listener, shrunk to fit the room."""
    L, W, H = dims
    for _ in range(40):
        pts = [np.array([lis[0] + radius * np.cos(base_yaw + np.deg2rad(a)),
                         lis[1] + radius * np.sin(base_yaw + np.deg2rad(a)), height])
               for a in LAYOUTS[layout]["az"]]
        if all(margin <= p[0] <= L - margin and margin <= p[1] <= W - margin and margin <= p[2] <= H - margin
               for p in pts):
            return pts, radius
        radius *= 0.9
    raise SystemExit("room too small to place a %s layout around the listener" % layout)
