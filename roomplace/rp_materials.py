"""Surface materials, room presets and statistical reverberation maths."""
import numpy as np

# Octave bands used for absorption / RT60 (Hz)
BANDS = np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])

# Typical textbook octave-band absorption coefficients, 125 Hz .. 4 kHz.
# The 8 kHz value is copied from 4 kHz.  These are approximations; real
# products vary, so treat them as sensible defaults rather than measurements.
_RAW = {
    "concrete":      (0.01, 0.01, 0.02, 0.02, 0.02, 0.03),
    "brick":         (0.03, 0.03, 0.03, 0.04, 0.05, 0.07),
    "plaster":       (0.01, 0.02, 0.02, 0.03, 0.04, 0.05),
    "drywall":       (0.29, 0.10, 0.05, 0.04, 0.07, 0.09),
    "glass":         (0.35, 0.25, 0.18, 0.12, 0.07, 0.04),
    "wood":          (0.15, 0.11, 0.10, 0.07, 0.06, 0.07),
    "plywood":       (0.28, 0.22, 0.17, 0.09, 0.10, 0.11),
    "tile":          (0.01, 0.01, 0.01, 0.01, 0.02, 0.02),
    "marble":        (0.01, 0.01, 0.01, 0.01, 0.02, 0.02),
    "metal":         (0.05, 0.05, 0.04, 0.03, 0.03, 0.03),
    "carpet":        (0.02, 0.06, 0.14, 0.37, 0.60, 0.65),
    "carpet_thick":  (0.08, 0.24, 0.57, 0.69, 0.71, 0.73),
    "curtain":       (0.07, 0.31, 0.49, 0.75, 0.70, 0.60),
    "acoustic_tile": (0.50, 0.70, 0.60, 0.70, 0.70, 0.50),
    "foam":          (0.11, 0.30, 0.90, 0.95, 0.97, 0.98),
    "audience":      (0.39, 0.57, 0.80, 0.94, 0.92, 0.87),
    "anechoic":      (1.00, 1.00, 1.00, 1.00, 1.00, 1.00),
}
MATERIALS = {k: np.array(v + (v[-1],)) for k, v in _RAW.items()}

# Walls are indexed [back(x=0), front(x=L), right(y=0), left(y=W), floor, ceiling]
WALL_NAMES = ["back", "front", "right", "left", "floor", "ceiling"]

PRESETS = {
    "bathroom":     dict(size=(2.6, 2.2, 2.4), floor="tile", ceiling="plaster", walls="tile"),
    "bedroom":      dict(size=(4.0, 3.5, 2.5), floor="carpet", ceiling="plaster", walls="drywall"),
    "living_room":  dict(size=(6.0, 4.5, 2.7), floor="wood", ceiling="plaster", walls="drywall"),
    "studio":       dict(size=(7.0, 5.0, 3.2), floor="wood", ceiling="acoustic_tile", walls="foam"),
    "office":       dict(size=(8.0, 6.0, 2.8), floor="carpet", ceiling="acoustic_tile", walls="drywall"),
    "classroom":    dict(size=(10.0, 8.0, 3.2), floor="tile", ceiling="acoustic_tile", walls="plaster"),
    "garage":       dict(size=(6.0, 6.0, 2.6), floor="concrete", ceiling="concrete", walls="concrete"),
    "concert_hall": dict(size=(40.0, 25.0, 16.0), floor="audience", ceiling="plaster", walls="wood"),
    "church":       dict(size=(45.0, 20.0, 22.0), floor="audience", ceiling="plaster", walls="brick"),
    "anechoic":     dict(size=(10.0, 8.0, 4.0), floor="anechoic", ceiling="anechoic", walls="anechoic"),
}


def get_material(name):
    key = name.strip().lower()
    if key not in MATERIALS:
        raise SystemExit("unknown material '%s' (try --list-materials)" % name)
    return MATERIALS[key]


def air_absorption(freqs, humidity=50.0):
    """Approximate intensity attenuation coefficient of air m(f) in 1/m."""
    return 5.5e-4 * (50.0 / max(humidity, 10.0)) * (np.asarray(freqs) / 1000.0) ** 1.7


def reverb_stats(dims, alpha6, model="eyring", m_air=None):
    """Per-band RT60 and diffuse-field energy for a shoebox room.

    Returns (rt60[7], e_rev[7], critical_distance[7]).  e_rev is the total
    reverberant energy of the impulse response in the convention where the
    direct sound has amplitude 1/r (energy 1/r^2).
    """
    L, W, H = dims
    areas = np.array([W * H, W * H, L * H, L * H, L * W, L * W])
    S, V = areas.sum(), L * W * H
    A = (areas[:, None] * alpha6).sum(0)
    abar = np.clip(A / S, 1e-4, 0.9999)
    air = 4.0 * (m_air if m_air is not None else 0.0) * V
    if model == "sabine":
        a_eff = A + air
    else:
        a_eff = -S * np.log(1.0 - abar) + air
    rt = 0.161 * V / np.maximum(a_eff, 1e-6)
    R = S * (np.exp(np.minimum(a_eff / S, 20.0)) - 1.0)  # room constant
    e_rev = 16.0 * np.pi / np.maximum(R, 1e-6)
    r_c = np.sqrt(R / (16.0 * np.pi))
    return rt, e_rev, r_c
