"""
songmap.py - structure analysis and transition planning for automix.

analyse_song()   turns a track into a SongMap: where the bars are, how loud / bass-heavy each bar
                 is, where the sections change, where the intro "arrives" and the outro "leaves",
                 the musical key (Camelot notation), and whether the track starts / ends abruptly.
plan_transition() looks at two SongMaps and picks *where* to leave A, *where* to enter B, how
                 long to overlap, and the recipe (volume curve, EQ, effect) - or decides that the
                 pair can't be beat-matched and should be cut / short-faded instead.

The recipe vocabulary (volume / EQ / effect) is borrowed from what a DJ-style automixer exposes:
  volume : smooth_crossfade | fade_in_cut_out | overlap | cut
  eq     : none | bass_swap
  effect : none | lowpass_in
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from scipy.stats import theilslopes

SR = 44100
PLANNER_VERSION = "3"      # written to feedback logs so a replay knows which planner made the picks

CAMELOT_MAJOR = {0: "8B", 7: "9B", 2: "10B", 9: "11B", 4: "12B", 11: "1B",
                 6: "2B", 1: "3B", 8: "4B", 3: "5B", 10: "6B", 5: "7B"}
CAMELOT_MINOR = {9: "8A", 4: "9A", 11: "10A", 6: "11A", 1: "12A", 8: "1A",
                 3: "2A", 10: "3A", 5: "4A", 0: "5A", 7: "6A", 2: "7A"}
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# ----------------------------------------------------------------------------
# Song map
# ----------------------------------------------------------------------------
@dataclass
class SongMap:
    dur: float
    t0: float                  # first audible time (skips digital silence)
    t1: float                  # last audible time
    beats: np.ndarray
    downbeats: np.ndarray      # bar starts, seconds
    bar_len: float             # median bar length, seconds
    energy: np.ndarray         # per bar, dB relative to the song's typical loud bar (0 = full)
    low: np.ndarray            # same, for the band below 150 Hz
    sections: np.ndarray       # bar indices where a new section starts
    intro_end: int             # first bar of sustained full energy
    outro_start: int           # bar after the last bar of sustained full energy
    key: str                   # Camelot, e.g. "8B"
    key_conf: float
    starts_abruptly: bool      # no fade-in
    ends_abruptly: bool        # no fade-out / ring-out
    start_level: float         # dB rel. loud level at the very start / end
    end_level: float
    pulse: np.ndarray = field(default_factory=lambda: np.zeros(0))   # per bar: do onsets land on the beat? (0..2)
    groove_start: int = 0      # first bar with a real beat, if the song opens with random percussion / a lone melody

    @property
    def groove_t(self):
        return self.bar_time(self.groove_start) if self.groove_start > 0 else 0.0

    @property
    def nbars(self):
        return len(self.downbeats)

    def bar_time(self, i):
        return float(self.downbeats[int(np.clip(i, 0, self.nbars - 1))])

    @property
    def intro_t(self):
        return self.bar_time(self.intro_end)

    @property
    def outro_t(self):
        return self.bar_time(self.outro_start) if self.outro_start < self.nbars else self.t1

    def tempo_at(self, t, half=20.0):
        """Tempo from a robust line fit through the beats within +-half seconds of t."""
        sel = self.beats[(self.beats >= t - half) & (self.beats <= t + half)]
        if len(sel) < 8:
            sel = self.beats
        return 60.0 / theilslopes(sel, np.arange(len(sel)))[0]

    def boundaries(self):
        """Bars that make good entry / exit points: section starts, the intro arrival, bar 0."""
        return set(int(s) for s in self.sections) | {0, int(self.intro_end)}


def to_dict(S):
    """Everything the planner reads from a song, as plain JSON-able data (for feedback logs)."""
    out = {}
    for k, v in S.__dict__.items():
        if isinstance(v, np.ndarray):
            out[k] = [round(float(x), 3) for x in v]
        elif isinstance(v, (np.floating, float)):
            out[k] = round(float(v), 4)
        elif isinstance(v, (np.integer, np.bool_)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def from_dict(d):
    d = dict(d)
    for k in ("beats", "downbeats", "energy", "low", "sections", "pulse"):
        if k in d:
            d[k] = np.asarray(d[k], dtype=int if k == "sections" else float)
    return SongMap(**d)


def key_distance(k1, k2):
    """Steps apart on the Camelot wheel (0 = same key; 1 = neighbour or relative; 2+ = clash)."""
    n1, n2 = int(k1[:-1]), int(k2[:-1])
    d = abs(n1 - n2)
    return min(d, 12 - d) + (0 if k1[-1] == k2[-1] else 1)


def _db(x):
    return 20 * np.log10(np.asarray(x) + 1e-6)


def _first_run(mask, k):
    for i in range(len(mask) - k + 1):
        if mask[i:i + k].all():
            return i
    return None


def estimate_key(mono22, sr22=22050):
    import librosa
    chroma = librosa.feature.chroma_stft(y=mono22, sr=sr22, n_fft=4096, hop_length=2048).mean(axis=1)
    best, best_score, scores = None, -2, []
    for tonic in range(12):
        for mode, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            sc = np.corrcoef(chroma, np.roll(prof, tonic))[0, 1]
            scores.append(sc)
            if sc > best_score:
                best, best_score = (tonic, mode), sc
    tonic, mode = best
    key = (CAMELOT_MAJOR if mode == "major" else CAMELOT_MINOR)[tonic]
    scores = np.sort(scores)
    return key, float(best_score - scores[-2])          # confidence = margin over the runner-up


def analyse_song(y, grid, verbose=True, label=""):
    """y: (2, n) float at SR. grid: a Grid (beats, downbeats) from automix.analyse()."""
    import librosa
    mono = y.mean(axis=0)
    n = len(mono)
    dur = n / SR

    # ---- audible bounds (tracks often carry a little digital silence at either end) ----------
    w = SR // 100
    fr = mono[: n // w * w].reshape(-1, w)
    r10 = np.sqrt((fr ** 2).mean(axis=1))
    act = np.where(r10 > 10 ** (-60 / 20))[0]
    t0 = float(act[0] * w / SR) if len(act) else 0.0
    t1 = float((act[-1] + 1) * w / SR) if len(act) else dur

    # ---- bars ----------------------------------------------------------------------------
    db = np.asarray(grid.downbeats, dtype=float)
    # Beat trackers only emit beats where there is rhythm, so a pad-only intro or a ringing outro
    # gets no bars at all. Extend the bar grid across the whole audible span at the fitted bar length.
    bl = float(theilslopes(db, np.arange(len(db)))[0]) if len(db) > 4 else 4 * 60.0 / grid.bpm
    before, t = [], db[0] - bl
    while t >= t0 - 0.5 * bl:
        before.append(t)
        t -= bl
    after, t = [], db[-1] + bl
    while t <= t1 - 0.6 * bl:
        after.append(t)
        t += bl
    db = np.concatenate([before[::-1], db, after])
    db = db[(db >= t0 - 0.25) & (db < t1 - 0.5)]
    bar_len = float(np.median(np.diff(db))) if len(db) > 2 else bl
    edges = np.append(db, min(db[-1] + bar_len, dur))
    lowsig = signal.sosfiltfilt(signal.butter(4, 150, "low", fs=SR, output="sos"), mono)
    def _rms(sig, a, b):
        seg = sig[int(a * SR):max(int(b * SR), int(a * SR) + 1)]
        return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 1e-6

    rms = np.array([_rms(mono, a, b) for a, b in zip(edges[:-1], edges[1:])])
    lrms = np.array([_rms(lowsig, a, b) for a, b in zip(edges[:-1], edges[1:])])
    e_db, l_db = _db(rms), _db(lrms)
    loud = lambda v: np.median(np.sort(v)[len(v) // 2:])
    energy, low = e_db - loud(e_db), l_db - loud(l_db)
    nb = len(db)

    # ---- intro arrival / outro departure: sustained near-full energy ---------------------------
    full = energy > -6.0
    i = _first_run(full, 4)
    intro_end = 0 if i is None else i
    j = _first_run(full[::-1], 4)
    outro_start = nb if j is None else nb - j

    # ---- groove: do each bar's onsets land on its beats? A real beat has strong onsets on the beat
    # and weak ones between; random percussion or a lone melody has no such contrast.
    # Linear (not dB) spectral flux, so that kicks and snares dominate as they do to the ear; the default
    # dB-scaled onset strength makes a quiet hi-hat louder than a kick.
    mel = librosa.feature.melspectrogram(y=mono, sr=SR, n_fft=2048, hop_length=512, n_mels=64, power=1.0)
    oenv = np.maximum(np.diff(mel, axis=1, prepend=mel[:, :1]), 0).sum(axis=0)
    def _fr(t):
        return int(np.clip(round(t * SR / 512), 1, len(oenv) - 2))
    step = bar_len / 4
    on_a, off_a = np.zeros(nb), np.zeros(nb)
    for i_, d_ in enumerate(db):
        on_a[i_] = np.mean([oenv[_fr(d_ + k * step) - 1:_fr(d_ + k * step) + 2].max() for k in range(4)])
        off_a[i_] = np.mean([oenv[_fr(d_ + (k + .5) * step) - 1:_fr(d_ + (k + .5) * step) + 2].max() for k in range(4)])
    tot = on_a + off_a
    loud_t = tot[energy > -6.0]
    ref_t = float(np.median(loud_t)) if len(loud_t) else 0.0
    if ref_t > 1e-9:
        ratio = np.clip((on_a - off_a) / (tot + 1e-12), 0, 1)       # 0 = no beat, 1 = all onsets on the beat
        pulse = np.where(tot >= 0.15 * ref_t, ratio, 0.0) * 2.0   # scaled so a clear beat is ~1.4-2
    else:
        pulse = np.ones(nb) * 2.0
    groove_start = 0
    k_ = _first_run(pulse >= 1.0, 3)
    if k_ is not None and 0 < k_ <= 12:            # only a short non-beat opening counts; long ambient intros don't
        groove_start = int(k_)

    # ---- sections: novelty of bar-level timbre/harmony ------------------------------------------
    m22 = librosa.resample(mono, orig_sr=SR, target_sr=22050)
    hop = 2048
    chroma = librosa.feature.chroma_stft(y=m22, sr=22050, n_fft=4096, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=m22, sr=22050, n_mfcc=13, n_fft=2048, hop_length=hop)[1:]
    ft = (np.arange(chroma.shape[1]) * hop + hop / 2) / 22050
    feats = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (ft >= a) & (ft < b)
        if not sel.any():
            sel = np.abs(ft - (a + b) / 2) == np.abs(ft - (a + b) / 2).min()
        feats.append(np.concatenate([chroma[:, sel].mean(1), mfcc[:, sel].mean(1)]))
    F = np.array(feats)
    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    Z[:, :12] *= 0.35            # chords change every bar or two; don't let harmony swamp section changes
    F = np.hstack([Z, (energy / 6)[:, None] * 3, (low / 6)[:, None] * 3])
    sim = F @ F.T / (np.linalg.norm(F, axis=1)[:, None] * np.linalg.norm(F, axis=1)[None, :] + 1e-9)
    K = 4
    kern = np.block([[np.ones((K, K)), -np.ones((K, K))], [-np.ones((K, K)), np.ones((K, K))]])
    nov = np.zeros(nb)
    for b_ in range(K, nb - K + 1):
        nov[b_] = (sim[b_ - K:b_ + K, b_ - K:b_ + K] * kern).sum()
    pk, _ = signal.find_peaks(nov, distance=4, height=nov.mean() + 0.5 * nov.std()) if nb > 2 * K else ([], None)
    sections = np.unique(np.concatenate([[0], pk, [intro_end], [outro_start if outro_start < nb else nb - 1]])).astype(int)

    # ---- abrupt start / end ----------------------------------------------------------------
    def rms_win(a, b):
        seg = mono[max(0, int(a * SR)):int(b * SR)]
        return float(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else 1e-9

    ref_loud = 10 ** (loud(e_db) / 20)
    ref_end = np.median([rms_win(t1 - 3 + k * 0.1, t1 - 3 + (k + 1) * 0.1) for k in range(20)])
    ref_start = np.median([rms_win(t0 + 1 + k * 0.1, t0 + 1 + (k + 1) * 0.1) for k in range(20)])
    lvl_end, lvl_start = rms_win(t1 - 0.12, t1), rms_win(t0 + 0.005, t0 + 0.125)
    ends_abruptly = lvl_end >= 0.5 * ref_end
    starts_abruptly = lvl_start >= 0.5 * ref_start

    key, kconf = estimate_key(m22)
    sm = SongMap(dur, t0, t1, np.asarray(grid.beats), db, bar_len, energy, low, sections,
                 intro_end, outro_start, key, kconf, bool(starts_abruptly), bool(ends_abruptly),
                 float(_db(lvl_start) - _db(ref_loud)), float(_db(lvl_end) - _db(ref_loud)),
                 pulse, groove_start)
    if verbose:
        print(f"  {label}: groove starts at bar {groove_start}")
        print(f"  {label}: key {key}, {nb} bars, intro ends bar {intro_end}, outro starts bar {outro_start}, "
              f"{len(sections)} section marks, starts {'abruptly' if starts_abruptly else 'with a fade'}, "
              f"ends {'abruptly' if ends_abruptly else 'with a fade'}")
    return sm


# ----------------------------------------------------------------------------
# Planner
# ----------------------------------------------------------------------------
@dataclass
class Plan:
    sync: bool                 # beat-match (tempo-meet) the two tracks?
    exit_t: float              # time in A where the overlap / cut begins
    entry_t: float             # time in B where B enters
    bars: int                  # overlap length in bars (0 = cut); for unsynced overlaps see overlap_s
    overlap_s: float           # overlap length in seconds when not synced
    volume: str
    eq: str
    effect: str
    cost: float
    gap: float                 # tempo gap after octave folding
    tempo_a: float
    tempo_b: float             # folded to A's metrical level
    natural: bool = False      # A plays out to its natural end and B starts at its natural start
    reasons: list = field(default_factory=list)
    parts: dict = field(default_factory=dict)      # every cost term, for tuning logs
    pause_s: float = 0.0       # silence between A and B for volume == 'cut_pause'

    def describe(self):
        vol = self.volume.replace("_", " ")
        if self.volume == "cut_pause":
            how = f"cut with a {self.pause_s:.1f} s pause"
        elif self.volume == "cut":
            how = "straight cut" + (" at the natural end/start" if self.natural else "")
        else:
            ln = f"{self.bars} bars" if self.sync else f"{self.overlap_s:.0f} s (no beat-matching)"
            how = f"{ln}, {vol}, EQ {self.eq.replace('_', ' ')}, effect {self.effect.replace('_', ' ')}"
        return how


def fold_to(tb, ta):
    """Octave-fold B's tempo to the level closest to A's (handles half/double-time readings)."""
    k = min((0.5, 1.0, 2.0), key=lambda k: abs(np.log2(tb * k / ta)))
    return tb * k


def plan_transition(A, B, eagerness=0.5, max_gap=0.10, force=None, tail_need=14.0, verbose=False):
    """
    Choose how to get from A to B. `eagerness` 0..1: 0 = let A play out and open B at its start
    (only the last few bars / first bar are considered); 1 = free to leave A early and skip B's
    intro, searching most of both songs for the best seam.
    force: optional dict with any of bars, volume, eq, effect, exit_t, entry_t, natural, pause_beats.
    """
    force = force or {}
    e = float(np.clip(eagerness, 0, 1))
    nbA, nbB = A.nbars, B.nbars

    # ---- candidate exits in A (bar starts, plus the natural end) -------------------------------
    reachA = int(round(6 + e * 0.75 * nbA))
    exits = [(i, A.bar_time(i)) for i in range(max(0, nbA - reachA), nbA)]
    if "exit_t" in force:
        i = int(np.argmin(np.abs(A.downbeats - force["exit_t"])))
        exits = [(i, A.bar_time(i))]
    # ---- candidate entries in B ------------------------------------------------------------------
    reachB = int(round(e * 0.5 * nbB))
    entries = {0}
    if e > 0 and B.groove_start > 0:
        entries.add(B.groove_start)        # where B's beat actually comes in
    # Feedback so far: every transition rated good enters B at (or right by) its start. Jumping into the
    # middle of B is only considered when the user asks for a more adventurous search.
    if e >= 0.6:
        entries |= {j for j in B.boundaries() if j <= reachB}
        entries |= {B.intro_end + 8 * k for k in range(0, 1 + reachB // 8) if B.intro_end + 8 * k <= reachB}
    entries = sorted(j for j in entries if j < nbB)
    if "entry_t" in force:
        entries = [int(np.argmin(np.abs(B.downbeats - force["entry_t"])))]

    if force.get("natural"):               # "let A play out, then start B": only the natural seam is allowed
        exits, entries = [], []

    barA, barB = A.bar_len, B.bar_len
    bounds_A, bounds_B = A.boundaries(), B.boundaries()
    keyd = key_distance(A.key, B.key) if min(A.key_conf, B.key_conf) > 0.02 else 0

    best = []

    def energy_at(S, i, field_="energy"):
        arr = getattr(S, field_)
        return float(arr[int(np.clip(i, 0, len(arr) - 1))])

    def consider(exit_i, exit_t, entry_j, entry_t, bars, natural=False):
        tA = A.tempo_at(exit_t)
        tB = fold_to(B.tempo_at(entry_t), tA)
        gap = abs(tB / tA - 1)
        sync = gap <= max_gap
        parts = {}
        if bars > 0 and not sync:
            bars_eff, ov_s = 0, 3.0                    # unsynced: short overlap in seconds only
        else:
            bars_eff, ov_s = bars, 0.0
        short = bars > 0 and not sync
        ovl = (bars * barA) if (bars > 0 and sync) else (ov_s if short else 0.0)
        end_t = exit_t + ovl
        # the overlap has to fit inside A and leave B enough room after it
        if end_t > A.t1 + 0.3:
            return
        if entry_t + ovl + tail_need > B.t1:
            return
        # energy at the seam
        eA0 = energy_at(A, exit_i) if exit_i is not None else A.end_level
        eA1 = energy_at(A, exit_i + max(bars, 1) - 1) if exit_i is not None else A.end_level
        eB0 = energy_at(B, entry_j) if entry_j is not None else B.start_level
        # ---- recipe ---------------------------------------------------------------------------
        decayA = (eA1 < -9) or (eA1 - eA0 < -6) or (natural and not A.ends_abruptly)
        quietB = eB0 < -6
        if bars == 0:
            volume = "cut"
        elif decayA:
            volume = "overlap"
        elif quietB:
            volume = "fade_in_cut_out"
        else:
            volume = "smooth_crossfade"
        both_bass = (exit_i is not None and energy_at(A, exit_i, "low") > -9
                     and energy_at(B, entry_j or 0, "low") > -9)
        eq = "bass_swap" if (bars > 0 and sync and not decayA and both_bass) else "none"
        effect = "lowpass_in" if (bars > 0 and (keyd >= 2 or not sync)) else "none"
        for k_, v in (("volume", volume), ("eq", eq), ("effect", effect)):
            if k_ in force and force[k_] != "auto":
                if k_ == "volume":
                    volume = force[k_]
                elif k_ == "eq":
                    eq = force[k_]
                else:
                    effect = force[k_]
        if "bars" in force and force["bars"] != bars:
            return
        if volume in ("cut", "cut_pause") and bars > 0:
            return
        if volume == "cut_pause" and bars == 0 and "volume" not in force:
            return
        # ---- costs ------------------------------------------------------------------------------
        c = 0.0
        if bars > 0:
            parts["tempo"] = (gap / max_gap) ** 2 * 0.8 if sync else (0.3 if (decayA and quietB) else 1.2)
        # overlap length preference (2-4 bars is the sweet spot; both ends feel natural)
        parts["length"] = {0: 0.35, 2: 0.0, 4: 0.04, 8: 0.3}.get(bars, 0.3) if sync or bars == 0 else 0.1
        # phrase alignment: the overlap should *end* on a boundary of A, and B should enter on one
        if natural or exit_i is None:
            parts["phrase A"] = 0.0
        else:
            end_bar = exit_i + (bars if sync else 0)
            if end_bar in bounds_A or end_bar >= A.outro_start or (end_bar - A.intro_end) % 8 == 0:
                parts["phrase A"] = 0.0
            elif (end_bar - A.intro_end) % 4 == 0:
                parts["phrase A"] = 0.4
            else:
                parts["phrase A"] = 1.0
        if exit_i is not None and not natural and exit_i in bounds_A:
            parts["exit on boundary"] = -0.2        # B takes over right where A's next section would start
        parts["phrase B"] = 0.0 if (entry_j is None or entry_j in bounds_B or entry_j == B.groove_start) else 0.8
        if B.groove_start > 0 and entry_t < B.groove_t - 0.5 * barB:
            parts["B opens without a beat"] = 0.6 * min(1.0, e / 0.5)
        # skipped / kept material (eagerness makes skipping cheap and keeping intros/outros dear)
        after_t = end_t
        skipA_full = max(0.0, min(A.outro_t, A.t1) - after_t)
        skipA_outro = max(0.0, A.t1 - max(after_t, A.outro_t))
        parts["skip A"] = skipA_full / 20 * (1.2 - e) + skipA_outro / 20 * 0.15
        keepA_outro = max(0.0, exit_t - A.outro_t)
        parts["A outro kept"] = e * keepA_outro / 20 * 0.5
        skipB_full = max(0.0, entry_t - max(B.t0, B.intro_t, B.groove_t))
        skipB_intro = max(0.0, min(entry_t, B.intro_t) - B.t0)
        parts["skip B"] = skipB_full / 20 * (2.4 - 1.5 * e) + skipB_intro / 20 * 0.15 * (1 - 0.5 * e)
        keepB_intro = max(0.0, B.intro_t - entry_t)
        parts["B intro kept"] = max(0.0, (e - 0.5) * 2) * keepB_intro / 20 * 0.5
        # level continuity
        gapdb = 0.0 if natural else abs(eA0 - eB0)     # a natural end is meant to be quiet
        parts["level"] = (0.15 if volume in ("cut", "cut_pause") else 0.2) * min(gapdb / 6, 3) * (0.5 if effect == "lowpass_in" else 1)
        if volume not in ("cut", "cut_pause") and effect == "lowpass_in":
            parts["key clash"] = 0.1 * max(bars, 1) / 4
        if volume == "cut_pause":
            parts["cut"] = 0.2
        elif volume == "cut":
            if natural:
                both_abrupt = A.ends_abruptly and B.starts_abruptly
                parts["cut"] = -1.5 if both_abrupt else 0.4
            else:
                parts["cut"] = 0.8
        total = sum(parts.values())
        best.append((total, dict(parts=parts, sync=sync, exit_t=exit_t, entry_t=entry_t, bars=bars_eff if sync else 0,
                                 ov_s=ov_s if short else 0.0, volume=volume, eq=eq, effect=effect, gap=gap,
                                 tA=tA, tB=tB, natural=natural)))

    bars_opts = [force["bars"]] if force.get("bars") else [0, 2, 4, 8]
    for exit_i, exit_t in exits:
        for entry_j in entries:
            entry_t = B.bar_time(entry_j)
            for bars in bars_opts:
                consider(exit_i, exit_t, entry_j, entry_t, bars)
    # the natural seam: A plays out, B starts from its first audible moment
    if "exit_t" not in force and "entry_t" not in force:
        consider(None, A.t1, None, B.t0, 0, natural=True)

    if not best:
        raise SystemExit("error: could not find any workable transition; try --overlap-bars 4 or a higher --eagerness")
    best.sort(key=lambda x: x[0])
    total, d = best[0]
    reasons = [f"{k} {v:+.2f}" for k, v in sorted(d["parts"].items(), key=lambda kv: -abs(kv[1])) if abs(v) >= 0.05][:4]
    plan = Plan(d["sync"], d["exit_t"], d["entry_t"], d["bars"], d["ov_s"], d["volume"], d["eq"], d["effect"],
                total, d["gap"], d["tA"], d["tB"], d["natural"], reasons,
                {k: round(float(v), 3) for k, v in d["parts"].items()},
                (force.get("pause_beats", 2) * 60.0 / d["tA"]) if d["volume"] == "cut_pause" else 0.0)
    if verbose:
        print("  runner-ups:")
        for t_, dd in best[1:4]:
            print(f"    cost {t_:+.2f}: leave A @{dd['exit_t']:.1f}s -> B @{dd['entry_t']:.1f}s, "
                  f"{dd['bars']} bars {dd['volume']}")
    return plan
