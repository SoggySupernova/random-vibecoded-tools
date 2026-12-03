#!/usr/bin/env python3
"""roomplace - place a stereo recording inside a virtual room, rendered binaurally.

Pipeline: shoebox image-source early reflections (per-wall, per-band material
absorption + air absorption) -> HRTF (built-in spherical head or SOFA file) ->
decorrelated diffuse late tail with per-band RT60 and diffuse-field interaural
coherence -> FFT convolution with the input.  Listen on headphones.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy.signal import oaconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rp_materials import MATERIALS, PRESETS, BANDS, get_material, air_absorption, WALL_NAMES
from rp_hrtf import SphericalHRTF, SofaHRTF
from rp_engine import build_ir


def vec(text, n, name):
    try:
        v = [float(x) for x in text.split(",")]
    except ValueError:
        v = []
    if len(v) != n:
        raise SystemExit("%s must be %d comma-separated numbers, e.g. 6,4,2.8" % (name, n))
    return np.array(v)


def parse_args():
    p = argparse.ArgumentParser(
        prog="roomplace", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example:\n  roomplace.py song.wav out.wav --preset living_room --distance 2.5 --azimuth 20\n"
               "  roomplace.py song.wav out.wav --room 12,8,4 --floor wood --ceiling acoustic_tile "
               "--walls brick --hrtf subject.sofa")
    p.add_argument("input", nargs="?")
    p.add_argument("output", nargs="?")
    g = p.add_argument_group("room")
    g.add_argument("--preset", choices=sorted(PRESETS), help="room size + materials preset")
    g.add_argument("--room", metavar="L,W,H", help="room size in metres (length,width,height)")
    g.add_argument("--materials", metavar="NAME", help="material for every surface")
    g.add_argument("--walls", metavar="NAME", help="material of the four walls")
    g.add_argument("--floor", metavar="NAME")
    g.add_argument("--ceiling", metavar="NAME")
    for w in ("front", "back", "left", "right"):
        g.add_argument("--wall-" + w, metavar="NAME", help="override one wall")
    g.add_argument("--absorption", type=float, metavar="A",
                   help="frequency-independent absorption coefficient 0..1 for all surfaces")
    g.add_argument("--temperature", type=float, default=20.0, help="air temperature in C (default 20)")
    g.add_argument("--humidity", type=float, default=50.0, help="relative humidity %% (default 50)")
    g.add_argument("--no-air", action="store_true", help="disable air absorption")
    g = p.add_argument_group("placement (x along length, y along width, z up; origin = back-right-floor corner)")
    g.add_argument("--listener", metavar="X,Y,Z", help="listener head position (default: 30%% of length, centre, 1.2 m)")
    g.add_argument("--yaw", type=float, help="listener facing, degrees CCW from +x (default: face the source)")
    g.add_argument("--source", metavar="X,Y,Z", help="centre of the stereo pair, absolute position")
    g.add_argument("--distance", type=float, help="source distance from listener in m (default 30%% of length)")
    g.add_argument("--azimuth", type=float, default=0.0, help="source azimuth relative to listener, deg, + = left")
    g.add_argument("--source-height", type=float, help="source height z in m (default: ear height)")
    g.add_argument("--spread", type=float, default=30.0, help="half-angle of the virtual speaker pair in deg (default 30)")
    g.add_argument("--layout", choices=["stereo", "mono"], default="stereo",
                   help="stereo: two virtual speakers; mono: downmix to one point source")
    g = p.add_argument_group("rendering")
    g.add_argument("--hrtf", default="builtin", metavar="builtin|FILE.sofa")
    g.add_argument("--head-radius", type=float, default=0.0875)
    g.add_argument("--hrtf-norm", choices=["scene", "diffuse", "none"], default="scene",
                   help="SOFA level. scene (default): early field gets the same energy as the built-in "
                        "model in this room, so dry/wet balance matches it; diffuse: match diffuse-field "
                        "level; none: keep the file's gain")
    g.add_argument("--fade-ms", type=float, help="early->late cross-fade length (default: 30 ms, "
                   "longer for large rooms; a longer fade starts the reverb tail sooner)")
    g.add_argument("--hrtf-info", metavar="FILE.sofa", help="describe a SOFA HRTF file and exit")
    g.add_argument("--hrtf-demo", nargs="+", metavar=("OUT.wav", "SOFA"),
                   help="blind front/back listening test comparing the built-in model and SOFA files, then exit")
    g.add_argument("--rear-cue", type=float, default=4.0,
                   help="built-in model: high-frequency loss for sources behind you, dB (default 4; try 8-10 if "
                        "front/back sound alike)")
    g.add_argument("--front-cue", type=float, default=0.0,
                   help="built-in model: ~3 kHz presence boost for sources in front, dB (default 0)")
    g.add_argument("--upmix", choices=["none", "surround5", "surround7"], default="none",
                   help="spread a stereo recording around you: direct sound stays in front, ambience/wide content "
                        "goes to decorrelated side/rear virtual speakers")
    g.add_argument("--upmix-amount", type=float, default=1.0, help="0 = fronts only .. 1 = full surround (default 1)")
    g.add_argument("--mix-ms", type=float, help="early/late mixing time (default from room volume)")
    g.add_argument("--max-order", type=int, default=40, help="maximum reflection order (default 40)")
    g.add_argument("--rt-model", choices=["eyring", "sabine"], default="eyring")
    g.add_argument("--direct-db", type=float, default=0.0, help="trim direct sound level")
    g.add_argument("--reverb-db", type=float, default=0.0, help="trim late reverb level")
    g.add_argument("--source-coherence", type=float, default=0.4,
                   help="correlation of the diffuse tails of the two speakers 0..1 (default 0.4)")
    g.add_argument("--max-ir", type=float, default=10.0, help="cap on IR length in s")
    g.add_argument("--seed", type=int, default=1)
    g = p.add_argument_group("live head tracking (phone as head tracker; wired headphones recommended)")
    g.add_argument("--live", action="store_true", help="play INPUT in real time, following the phone's head yaw")
    g.add_argument("--track-test", action="store_true", help="only run the phone tracker and show yaw (no audio)")
    g.add_argument("--simulate", metavar="OUT.wav", help="run the live engine offline over a head-motion path")
    g.add_argument("--sim-path", metavar="CSV", help="t_seconds,yaw_degrees[,pitch_degrees] rows for --simulate (default: slow +-60 sweep)")
    g.add_argument("--tracker-port", type=int, default=8443)
    g.add_argument("--cert", help="TLS certificate (default: self-signed, generated)")
    g.add_argument("--key", help="TLS private key")
    g.add_argument("--flip-yaw", action="store_true", help="invert head-turn direction (also: f key / phone button)")
    g.add_argument("--live-step", type=float, help="yaw grid resolution in degrees (default 3, or 5 with pitch)")
    g.add_argument("--pitch-max", type=float, default=45.0,
                   help="max head pitch (up/down) pre-rendered in --live, degrees; 0 = yaw only (default 45)")
    g.add_argument("--pitch-step", type=float, default=15.0, help="pitch grid resolution in degrees (default 15)")
    g.add_argument("--block", type=int, default=512, help="audio block size in samples (default 512)")
    g.add_argument("--device", help="sounddevice output device name or index")
    g.add_argument("--live-rate", type=int, help="output sample rate (default: device default)")
    g.add_argument("--no-loop", action="store_true", help="play once instead of looping")
    g = p.add_argument_group("output")
    g.add_argument("--normalize", choices=["rms", "peak", "none"], default="rms",
                   help="rms: match input loudness (peak-guarded); peak: -1 dBFS; none")
    g.add_argument("--trim-tail", action="store_true", help="cut output to the input length")
    g.add_argument("--subtype", help="libsndfile subtype, e.g. PCM_16, PCM_24, FLOAT")
    g.add_argument("--save-ir", metavar="FILE", help="write the 4-channel IR (LL,LR,RL,RR: speaker->ear)")
    g.add_argument("--list-materials", action="store_true")
    g.add_argument("--list-presets", action="store_true")
    g.add_argument("-q", "--quiet", action="store_true")
    return p.parse_args()


def read_audio(path):
    try:
        x, fs = sf.read(path, always_2d=True, dtype="float32")
    except Exception:
        if not shutil_which("ffmpeg"):
            raise
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-c:a", "pcm_f32le", tmp], check=True)
        x, fs = sf.read(tmp, always_2d=True, dtype="float32")
        os.remove(tmp)
    return x, fs


def shutil_which(name):
    import shutil
    return shutil.which(name)


def build_room(a):
    pre = PRESETS.get(a.preset, {}) if a.preset else {}
    if a.room:
        dims = vec(a.room, 3, "--room")
    elif pre:
        dims = np.array(pre["size"], float)
    else:
        raise SystemExit("give --room L,W,H or --preset (see --list-presets)")
    if np.any(dims <= 0.5):
        raise SystemExit("room dimensions must be > 0.5 m")
    names = [None] * 6  # back, front, right, left, floor, ceiling
    base = a.materials or pre.get("walls") or "plaster"
    walls = a.walls or a.materials or pre.get("walls") or base
    names[0:4] = [walls] * 4
    names[4] = a.floor or a.materials or pre.get("floor") or "wood"
    names[5] = a.ceiling or a.materials or pre.get("ceiling") or "plaster"
    for i, w in enumerate(("back", "front", "right", "left")):
        v = getattr(a, "wall_" + w)
        if v:
            names[i] = v
    if a.absorption is not None:
        alpha = np.full((6, len(BANDS)), float(np.clip(a.absorption, 0, 1)))
        names = ["a=%.2f" % a.absorption] * 6
    else:
        alpha = np.stack([get_material(n) for n in names])
    return dict(dims=dims, alpha=alpha, names=names)


def scene_gain(room, sources, lis, yaw, hrtf, ref, fs, opt, n_fft, n_yaw=4):
    """Scale for `hrtf` so the early field (direct + image sources) of THIS scene has the same
    energy as with the reference model.  Keeps the dry/early-to-late-tail balance HRTF-independent."""
    from rp_engine import EarlyGeometry
    def energy(h):
        tot = 0.0
        for s in sources:
            g = EarlyGeometry(room, s, lis, h, fs, opt["c"], opt["t_mix"], opt["fade"], n_fft,
                              opt["m_air"], opt["max_order"], opt["direct_db"])
            for k in range(n_yaw):
                l, r, _ = g.render(yaw + 2 * np.pi * k / n_yaw)
                tot += float((l ** 2).sum() + (r ** 2).sum())
        return tot
    return float(np.sqrt(energy(ref) / max(energy(hrtf), 1e-30)))


def prepare(a, fs_target=None):
    x, fs = read_audio(a.input)
    if fs_target and fs_target != fs:
        from fractions import Fraction
        from scipy.signal import resample_poly
        fr = Fraction(fs_target, fs).limit_denominator(1000)
        x = resample_poly(x, fr.numerator, fr.denominator, axis=0).astype(np.float32)
        fs = fs_target
    if x.shape[1] > 2:
        print("warning: %d channels, using the first two" % x.shape[1], file=sys.stderr)
        x = x[:, :2]
    if a.layout == "mono" or x.shape[1] == 1:
        x = x.mean(1, keepdims=True)
    if a.upmix != "none":
        if x.shape[1] != 2:
            raise SystemExit("--upmix needs a stereo input (and not --layout mono)")
        from rp_upmix import upmix
        x = upmix(x, fs, a.upmix, a.upmix_amount)
    n_src = x.shape[1]

    room = build_room(a)
    L, W, H = room["dims"]
    c = 331.3 + 0.606 * a.temperature
    lis = vec(a.listener, 3, "--listener") if a.listener else np.array([0.3 * L, 0.5 * W, min(1.2, 0.5 * H)])
    if a.source:
        centre = vec(a.source, 3, "--source")
        if a.yaw is not None:
            yaw = np.deg2rad(a.yaw)
        else:
            yaw = np.arctan2(centre[1] - lis[1], centre[0] - lis[0])
    else:
        dist = a.distance if a.distance else float(np.clip(0.3 * L, 1.0, 6.0))
        yaw = np.deg2rad(a.yaw) if a.yaw is not None else 0.0
        ang = yaw + np.deg2rad(a.azimuth)
        centre = lis + dist * np.array([np.cos(ang), np.sin(ang), 0.0])
        if a.source_height is not None:
            centre[2] = a.source_height
    dv = centre - lis
    dist = np.linalg.norm(dv[:2]) if np.linalg.norm(dv[:2]) > 0 else np.linalg.norm(dv)
    if a.source_height is not None and a.source:
        centre[2] = a.source_height
    sources = []
    if a.upmix != "none":
        from rp_upmix import speaker_positions
        sources, r_used = speaker_positions(a.upmix, lis, np.arctan2(dv[1], dv[0]), dist, centre[2], room["dims"])
        if r_used < dist - 1e-6:
            print("note: speaker circle shrunk from %.1f to %.1f m to fit the room" % (dist, r_used), file=sys.stderr)
            dist = r_used
    elif n_src == 2:
        horiz = dv[:2] / max(np.linalg.norm(dv[:2]), 1e-9)
        perp = np.array([-horiz[1], horiz[0], 0.0])  # towards the listener's left
        half = dist * np.tan(np.deg2rad(a.spread))
        sources = [centre + half * perp, centre - half * perp]  # L speaker, R speaker
    else:
        sources = [centre]
    for nm, pt in [("listener", lis)] + [("source", s) for s in sources]:
        if np.any(pt < 0.05) or np.any(pt > room["dims"] - 0.05):
            raise SystemExit("%s position %s is outside the room (%.1f x %.1f x %.1f m)" % (
                nm, np.round(pt, 2).tolist(), L, W, H))

    m_air = np.zeros(len(BANDS)) if a.no_air else air_absorption(BANDS, a.humidity)
    V = L * W * H
    t_mix = (a.mix_ms / 1000.0) if a.mix_ms else float(np.clip((50.0 + 0.0117 * V) / 1000.0, 0.04, 0.20))
    opt = dict(c=c, m_air=m_air, rt_model=a.rt_model, t_mix=t_mix, fade=(a.fade_ms / 1000.0 if a.fade_ms else (min(0.03, 0.4 * t_mix) if t_mix < 0.075 else 0.75 * t_mix)),
               max_ir=a.max_ir, seed=a.seed, src_coh=float(np.clip(a.source_coherence, 0, 0.99)),
               reverb_db=a.reverb_db, direct_db=a.direct_db, max_order=a.max_order)

    n_fft_probe = 1 << int(np.ceil(np.log2((t_mix + 0.04) * fs)))
    opt["fade"] = min(opt["fade"], 0.9 * t_mix)
    if a.hrtf == "builtin":
        hrtf = SphericalHRTF(fs, n_fft_probe, c, a.head_radius, a.rear_cue, a.front_cue)
    else:
        hrtf = SofaHRTF(a.hrtf, fs, n_fft_probe, "diffuse" if a.hrtf_norm == "diffuse" else "none")
        if a.hrtf_norm == "scene":
            ref = SphericalHRTF(fs, n_fft_probe, c, a.head_radius, a.rear_cue, a.front_cue)
            g = scene_gain(room, sources, lis, yaw, hrtf, ref, fs, opt, n_fft_probe)
            hrtf.ir *= g
            hrtf.gain_db = 20 * np.log10(g)
            hrtf.name = hrtf.name.split(", level")[0] + ", level %+.1f dB to match built-in balance)" % hrtf.gain_db

    return SimpleNamespace(x=x, fs=fs, room=room, lis=lis, yaw=yaw, sources=sources, opt=opt,
                           hrtf=hrtf, dist=dist, c=c, V=V, dims=(L, W, H), n_src=n_src)


def start_tracker(a):
    from rp_tracker import HeadTracker, TrackerServer, key_listener
    tr = HeadTracker(flip=a.flip_yaw)
    srv = TrackerServer(tr, port=a.tracker_port, cert=a.cert, key=a.key).start()
    print("\nOn your phone (same Wi-Fi) open:  %s" % srv.url, file=sys.stderr)
    try:
        import qrcode
        q = qrcode.QRCode(border=1)
        q.add_data(srv.url)
        q.print_ascii(out=sys.stderr, invert=True)
    except ImportError:
        pass
    print("Accept the certificate warning, tap 'Start sensors', put the phone on your head, then"
          " 'Recenter in 5 s'.\nOptional pitch (looking up/down): 'Calibrate pitch', look straight, nod DOWN once.\n"
          "Keys here: r = recenter, f = flip yaw, n = calibrate pitch, p = flip pitch, q = quit.\n", file=sys.stderr)
    key_listener(tr)
    return tr


def run_track_test(a):
    tr = start_tracker(a)
    try:
        while not tr.stop.is_set():
            yaw, pitch, age = tr.get_pose()
            deg = np.rad2deg(yaw)
            bar = [" "] * 41
            bar[int(np.clip(round(deg / 180 * 20), -20, 20)) + 20] = "#"
            bar[20] = "|" if bar[20] == " " else bar[20]
            state = "no phone yet" if age == float("inf") else ("STALE" if age > 1 else "ok")
            print("\r%s %+7.1f deg (left +)  pitch %+5.1f (up +)%s  %-12s" % (
                "".join(bar), deg, np.rad2deg(pitch), "" if tr.pitch_calibrated else " [not calibrated]", state),
                end="", file=sys.stderr)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    print(file=sys.stderr)


def run_live(a):
    import rp_live
    fs_target = a.live_rate
    if a.live:  # fail early, before the slow pre-render
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise SystemExit("live playback needs sounddevice: pip install sounddevice "
                             "(Linux also needs libportaudio2).  Details: %s" % e)
        if not fs_target:
            try:
                dev = int(a.device) if a.device and a.device.isdigit() else a.device
                fs_target = int(sd.query_devices(dev, "output")["default_samplerate"])
            except Exception as e:
                raise SystemExit("cannot query the audio device (%s); check --device or pass "
                                 "--live-rate" % e)
    sc = prepare(a, fs_target)
    if sc.n_src == 1:
        sc.x = np.repeat(sc.x, 1, axis=1)
    err = sys.stderr
    print("room %.1f x %.1f x %.1f m  |  %s  |  %d Hz, block %d (%.1f ms)" % (
        *sc.dims, sc.hrtf.name, sc.fs, a.block, 1e3 * a.block / sc.fs), file=err)

    def prog(i, n):
        print("\rpre-rendering yaw grid %3d%%" % (100 * i / n), end="", file=err)
    t0 = time.time()
    step = a.live_step or (3.0 if a.pitch_max <= 0 else 5.0)
    eng = rp_live.LiveEngine(sc, step, a.block, progress=None if a.quiet else prog,
                             pitch_max=a.pitch_max, pitch_step=a.pitch_step)
    if eng.Gp > 1:
        print("\npitch: %d rows (+-%g deg) will render in the background once pitch is calibrated "
              "(~%.0f MB)%s" % (eng.Gp, a.pitch_max, eng.pitch_mem_mb(),
                              "  -- large: try --pitch-step 20 or --live-step 6" if eng.pitch_mem_mb() > 1500 else ""),
              file=err)
    gain = rp_live.match_level(eng, sc.x, sc.yaw)
    print("\r%d yaw positions x %d speaker(s), %d image sources, tail %.1f s, ready in %.1f s (gain %.2f)" % (
        eng.G, eng.S, eng.n_images, eng.tail_td.shape[2] / sc.fs, time.time() - t0, gain), file=err)

    if a.simulate:
        if a.sim_path:
            pts = np.loadtxt(a.sim_path, delimiter=",", ndmin=2)
            fn = lambda t: np.deg2rad(np.interp(t, pts[:, 0], pts[:, 1]))
            pfn = (lambda t: np.deg2rad(np.interp(t, pts[:, 0], pts[:, 2]))) if pts.shape[1] > 2 else None
        else:
            fn = lambda t: np.deg2rad(60.0 * np.sin(2 * np.pi * t / 8.0))
            pfn = None
        y = rp_live.simulate(eng, sc.x, fn, sc.yaw, pfn)
        pk = np.abs(y).max()
        if pk > 0.98:
            y *= 0.98 / pk
        sf.write(a.simulate, y, sc.fs, subtype="PCM_24")
        print("wrote %s (%.1f s)" % (a.simulate, len(y) / sc.fs), file=err)
        return

    tr = start_tracker(a)
    try:
        rp_live.play(eng, sc.x, tr, sc.yaw, device=a.device, loop=not a.no_loop, quiet=a.quiet)
    except KeyboardInterrupt:
        pass
    finally:
        tr.stop.set()


def run_hrtf_demo(a):
    from rp_demo import make_demo
    fs, n_fft = a.live_rate or 48000, 4096
    out, files = a.hrtf_demo[0], a.hrtf_demo[1:]
    items = [("built-in model (rear cue %g dB, front cue %g dB)" % (a.rear_cue, a.front_cue),
              SphericalHRTF(fs, n_fft, 343.0, a.head_radius, a.rear_cue, a.front_cue), n_fft)]
    items += [(os.path.basename(f), SofaHRTF(f, fs, n_fft, "diffuse"), n_fft) for f in files]
    y, key = make_demo(items, fs)
    sf.write(out, y, fs, subtype="PCM_24")
    print("wrote %s (%.0f s). Headphones on, no head movement. Each section starts with N beeps;\n"
          "write down F (front) or B (back) for each of the 8 noise bursts, then compare:\n" % (out, len(y) / fs))
    for k in key:
        print("   " + k)


def main():
    a = parse_args()
    if a.hrtf_demo:
        return run_hrtf_demo(a)
    if a.list_materials:
        print("%-14s" % "material", *["%6d" % b for b in BANDS], sep=" ")
        for k, v in MATERIALS.items():
            print("%-14s" % k, *["%6.2f" % x for x in v], sep=" ")
        return
    if a.hrtf_info:
        from rp_hrtf import describe_sofa
        return describe_sofa(a.hrtf_info)
    if a.list_presets:
        for k, v in PRESETS.items():
            print("%-13s %s m  floor=%s ceiling=%s walls=%s" % (
                k, "x".join("%g" % s for s in v["size"]), v["floor"], v["ceiling"], v["walls"]))
        return
    if a.track_test:
        return run_track_test(a)
    if a.live or a.simulate:
        if not a.input:
            raise SystemExit("usage: roomplace.py INPUT --live [options]")
        return run_live(a)
    if not a.input or not a.output:
        raise SystemExit("usage: roomplace.py INPUT OUTPUT [options]   (--help for details)")

    t0 = time.time()
    sc = prepare(a)
    x, fs, room, lis, yaw, sources, opt, hrtf, dist, c, V = (
        sc.x, sc.fs, sc.room, sc.lis, sc.yaw, sc.sources, sc.opt, sc.hrtf, sc.dist, sc.c, sc.V)
    L, W, H = sc.dims
    n_src = sc.n_src
    ir, st = build_ir(room, sources, lis, yaw, hrtf, fs, opt)
    if not a.quiet:
        e = sys.stderr
        print("room      %.1f x %.1f x %.1f m (%.0f m3)  c=%.1f m/s" % (L, W, H, V, c), file=e)
        print("surfaces  back=%s front=%s right=%s left=%s floor=%s ceiling=%s" % tuple(room["names"]), file=e)
        print("RT60 (s)  " + "  ".join("%d:%.2f" % (b, r) for b, r in zip(BANDS, st["rt"])), file=e)
        print("critical distance %.2f m (source at %.2f m) -> %s" % (
            st["r_c"].mean(), dist, "mostly direct" if dist < st["r_c"].mean() else "reverb-dominated"), file=e)
        print("HRTF      %s" % hrtf.name, file=e)
        print("IR        %d image sources, mixing time %.0f ms, length %.2f s, %d speaker(s)" % (
            st["n_images"], 1000 * st["t_mix"], st["length"], len(sources)), file=e)

    # convolve: out_ear = sum over speakers of  in_speaker * IR[speaker, ear]
    y = np.zeros((x.shape[0] + ir.shape[2] - 1, 2), np.float64)
    for s in range(n_src):
        for ear in range(2):
            y[:, ear] += oaconvolve(x[:, s].astype(np.float64), ir[s, ear])
    if a.trim_tail:
        y = y[:x.shape[0]]

    ref = y[:x.shape[0]]
    if a.normalize == "rms":
        pin = np.sum(np.mean(x.astype(np.float64) ** 2, axis=0)) / min(x.shape[1], 2)  # total power per ear
        g = np.sqrt(pin) / max(np.sqrt(np.mean(ref ** 2)), 1e-12)
        y *= g
        pk = np.abs(y).max()
        if pk > 0.98:
            y *= 0.98 / pk
    elif a.normalize == "peak":
        y *= 0.891 / max(np.abs(y).max(), 1e-12)
    sub = a.subtype or ("PCM_24" if os.path.splitext(a.output)[1].lower() in (".wav", ".flac") else None)
    sf.write(a.output, y.astype(np.float32), fs, subtype=sub)
    if a.save_ir:
        sf.write(a.save_ir, ir.reshape(-1, ir.shape[2]).T.astype(np.float32), fs, subtype="FLOAT")
    if not a.quiet:
        print("wrote %s (%.1f s, %d Hz) in %.1f s" % (a.output, len(y) / fs, fs, time.time() - t0), file=sys.stderr)


if __name__ == "__main__":
    main()
