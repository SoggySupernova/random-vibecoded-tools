"""Real-time head-tracked renderer.

Structure (all convolution is uniform-partitioned, FFT based):
  early  : block B, IR = early reflections for the current head yaw.  A grid of
           pre-rendered, pre-transformed IRs is switched with a one-block
           crossfade; both candidates share one input spectrum history.
  late 1 : block B, covers the first 2*BS samples of the (yaw independent) tail.
  late 2 : block BS (large), covers the rest of the tail.  Its output is used
           2 big blocks later, so it can be computed on a worker thread with a
           whole big block of slack.
"""
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft as sfft
from scipy.signal import oaconvolve

from rp_engine import EarlyGeometry, prepare_static


class PartitionedConvolver:
    """Uniform partitioned convolution with a shared input spectrum history."""

    def __init__(self, B, n_src, n_parts):
        self.B, self.K, self.P, self.S = B, B + 1, max(n_parts, 1), n_src
        self.prev = np.zeros((B, n_src), np.float32)
        self.fdl = np.zeros((self.P, n_src, self.K), np.complex64)
        self.pos = 0

    def push(self, x):
        buf = np.concatenate([self.prev, x.astype(np.float32)], 0)
        X = sfft.rfft(buf, axis=0).T  # (S, K)
        self.pos = (self.pos - 1) % self.P
        self.fdl[self.pos] = X
        self.prev = x.astype(np.float32).copy()

    def mix(self, H):
        """H: (P, S, 2, K) complex64 -> (B, 2) float32 for the latest pushed block."""
        P = H.shape[0]
        idx = (self.pos + np.arange(P)) % self.P
        F = self.fdl[idx]  # (P,S,K)
        Y = np.einsum("psk,psek->ek", F, H, optimize=False)
        return sfft.irfft(Y, n=2 * self.B, axis=-1)[:, self.B:].T.astype(np.float32)


def partition(ir, B, n_parts=None):
    """ir (S,2,N) -> (P,S,2,K) complex64 partition spectra."""
    S, _, N = ir.shape
    P = n_parts or max(1, -(-N // B))
    pad = np.zeros((S, 2, P * B), np.float32)
    pad[:, :, :min(N, P * B)] = ir[:, :, :P * B]
    seg = np.zeros((S, 2, P, 2 * B), np.float32)
    seg[..., :B] = pad.reshape(S, 2, P, B)
    return np.ascontiguousarray(sfft.rfft(seg, axis=-1).transpose(2, 0, 1, 3)).astype(np.complex64)


class LiveEngine:
    def __init__(self, scene, step_deg=3.0, block=512, big_factor=8, progress=None,
                 pitch_max=0.0, pitch_step=15.0):
        fs, B = scene.fs, block
        self.fs, self.B, self.S = fs, B, len(scene.sources)
        self.step = np.deg2rad(step_deg)
        self.G = int(round(360.0 / step_deg))
        self.step = 2 * np.pi / self.G
        tail, stats, n_fft = prepare_static(scene.room, self.S, fs, scene.opt)
        self.stats = stats
        opt = scene.opt
        geoms = [EarlyGeometry(scene.room, s, scene.lis, scene.hrtf, fs, opt["c"], opt["t_mix"],
                               opt["fade"], n_fft, opt["m_air"], opt["max_order"], opt["direct_db"])
                 for s in scene.sources]
        self.n_images = sum(len(g.r) for g in geoms)
        n_cut = min(n_fft, int((opt["t_mix"] + 0.03) * fs))
        self.n_cut = n_cut

        # --- grid of early responses: absolute room yaw x head pitch.  Pitch 0 is rendered now;
        #     other pitch rows are rendered on demand in the background (start_pitch_render).
        self.geoms, self.n_fft = geoms, n_fft
        self.P_e = max(1, -(-n_cut // B))
        self.pstep = float(pitch_step)
        if pitch_max > 0:
            k = int(np.floor(pitch_max / self.pstep + 1e-9))
            self.pitches = np.deg2rad(np.arange(-k, k + 1) * self.pstep)
        else:
            self.pitches = np.zeros(1)
        self.Gp = len(self.pitches)
        self.pstep_rad = np.deg2rad(self.pstep)
        self.p0 = int(np.argmin(np.abs(self.pitches)))
        self.rows = [None] * self.Gp
        self.grid_td, self.rows[self.p0] = self._render_row(self.p0, os.cpu_count() or 1, progress)
        self.tail_td = tail
        self.early = PartitionedConvolver(B, self.S, self.P_e)
        self._pitch_thread = None

        # --- static tail: two stages
        self.BS = B * big_factor
        split = 2 * self.BS
        N = tail.shape[2]
        n1 = min(N, split)
        self.H1 = partition(tail[:, :, :n1], B)
        self.c1 = PartitionedConvolver(B, self.S, self.H1.shape[0])
        self.has2 = N > split
        if self.has2:
            self.H2 = partition(tail[:, :, split:], self.BS)
            self.c2 = PartitionedConvolver(self.BS, self.S, self.H2.shape[0])
            self.pool = ThreadPoolExecutor(max_workers=1)
        self.big_buf = np.zeros((self.BS, self.S), np.float32)
        self.big_fill = 0
        self.future = None
        self.play2 = np.zeros((self.BS, 2), np.float32)
        self.play2_off = 0
        self.cur = 0
        self.gain = 1.0
        self.reset_state()  # also sets cur_p

    def _render_row(self, ip, workers, progress=None):
        """Early-response spectra for every yaw at pitch row `ip`: (td (G,S,2,n_cut), H (G,P,S,2,K))."""
        B, n_cut, G, S = self.B, self.n_cut, self.G, self.S
        grid = np.zeros((G, S, 2, n_cut), np.float32)
        tasks = [(g, sidx) for g in range(G) for sidx in range(S)]
        done, lock = [0], threading.Lock()

        def work(t):
            g, sidx = t
            l, r, _ = self.geoms[sidx].render(g * self.step, float(self.pitches[ip]))
            grid[g, sidx, 0], grid[g, sidx, 1] = l[:n_cut], r[:n_cut]
            with lock:
                done[0] += 1
                if progress and done[0] % 8 == 0:
                    progress(done[0], len(tasks))

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            list(ex.map(work, tasks))
        if progress:
            progress(len(tasks), len(tasks))
        H = np.stack([partition(grid[g], B, self.P_e) for g in range(G)])
        return grid, H

    def start_pitch_render(self):
        """Render the remaining pitch rows in the background (idempotent)."""
        if self.Gp <= 1 or self._pitch_thread is not None:
            return

        def run():
            order = sorted((k for k in range(self.Gp) if k != self.p0), key=lambda k: abs(self.pitches[k]))
            for k in order:
                self.rows[k] = self._render_row(k, max(1, (os.cpu_count() or 2) - 1))[1]

        self._pitch_thread = threading.Thread(target=run, daemon=True)
        self._pitch_thread.start()

    def wait_ready(self):
        if self._pitch_thread is not None:
            self._pitch_thread.join()

    @property
    def rows_ready(self):
        return sum(r is not None for r in self.rows)

    def pitch_mem_mb(self):
        return self.Gp * self.G * self.P_e * self.S * 2 * (self.B + 1) * 8 / 1e6

    def reset_state(self, cur=None, cur_p=None):
        """Clear all convolution history (and optionally jump to a grid position)."""
        for c in (self.early, self.c1, getattr(self, "c2", None)):
            if c is not None:
                c.prev[:] = 0
                c.fdl[:] = 0
        if self.future is not None:
            self.future.result()
            self.future = None
        self.big_buf[:] = 0
        self.big_fill = 0
        self.play2[:] = 0
        self.play2_off = 0
        if cur is not None:
            self.cur = cur
        self.cur_p = self.p0 if cur_p is None else cur_p

    def grid_index(self, yaw):
        return int(np.round((yaw % (2 * np.pi)) / self.step)) % self.G

    def _c2_job(self, blk):
        self.c2.push(blk)
        y = np.empty((self.BS, 2), np.float32)
        y[:] = self.c2.mix(self.H2)
        return y

    def reference_ir(self, yaw):
        """Full IR (S,2,N) for a fixed yaw, used for level matching and tests."""
        g = self.grid_index(yaw)
        ir = self.tail_td.astype(np.float64).copy()
        ir[:, :, :self.n_cut] += self.grid_td[g]
        return ir

    def process(self, x, head_yaw, head_pitch=0.0):
        """x: (B,S) float32 -> (B,2) float32 for a head facing head_yaw (rad, room frame),
        looking head_pitch rad above the horizon."""
        B = self.B
        iy, ip = self.cur, self.cur_p
        d = (head_yaw - self.cur * self.step + np.pi) % (2 * np.pi) - np.pi
        if abs(d) > 0.65 * self.step:
            iy = self.grid_index(head_yaw)
        if self.Gp > 1:
            p = float(np.clip(head_pitch, self.pitches[0], self.pitches[-1]))
            if abs(p - self.pitches[ip]) > 0.65 * self.pstep_rad:
                ready = [k for k in range(self.Gp) if self.rows[k] is not None]
                ip = min(ready, key=lambda k: abs(self.pitches[k] - p))
        self.early.push(x)
        y = self.early.mix(self.rows[self.cur_p][self.cur])
        if (iy, ip) != (self.cur, self.cur_p):
            y2 = self.early.mix(self.rows[ip][iy])
            w = (0.5 - 0.5 * np.cos(np.pi * (np.arange(B) + 0.5) / B)).astype(np.float32)[:, None]
            y = (1 - w) * y + w * y2
            self.cur, self.cur_p = iy, ip
        # tail stage 1
        self.c1.push(x)
        y = y + self.c1.mix(self.H1)
        # tail stage 2
        if self.has2:
            y = y + self.play2[self.play2_off:self.play2_off + B]
            self.play2_off += B
            self.big_buf[self.big_fill:self.big_fill + B] = x
            self.big_fill += B
            if self.big_fill == self.BS:
                if self.future is not None:
                    self.play2 = self.future.result()
                self.play2_off = 0
                self.future = self.pool.submit(self._c2_job, self.big_buf.copy())
                self.big_fill = 0
        return y * self.gain


def match_level(engine, x, yaw0, seconds=10.0):
    """Set engine.gain so the front-facing render has the same RMS as the input."""
    n = int(seconds * engine.fs)
    seg = x[:n].astype(np.float64)
    ir = engine.reference_ir(yaw0)
    y = np.zeros((len(seg) + ir.shape[2] - 1, 2))
    for s in range(engine.S):
        for e in range(2):
            y[:, e] += oaconvolve(seg[:, s], ir[s, e])
    y = y[:len(seg)]
    pin = np.sum(np.mean(seg ** 2, axis=0)) / min(engine.S, 2)   # total input power per ear
    engine.gain = float(np.sqrt(pin) / max(np.sqrt(np.mean(y ** 2)), 1e-12))
    return engine.gain


def simulate(engine, x, yaw_fn, base_yaw, pitch_fn=None):
    """Offline block-by-block run of exactly the live code path.
    yaw_fn(t_seconds) -> head yaw delta (rad); pitch_fn(t) -> pitch (rad, up +).  Returns (N,2)."""
    if pitch_fn is not None and engine.Gp > 1:
        engine.start_pitch_render()
        engine.wait_ready()
    B = engine.B
    n_blocks = -(-len(x) // B)
    xp = np.zeros((n_blocks * B, engine.S), np.float32)
    xp[:len(x)] = x
    out = np.zeros((n_blocks * B, 2), np.float32)
    for i in range(n_blocks):
        t = i * B / engine.fs
        out[i * B:(i + 1) * B] = engine.process(xp[i * B:(i + 1) * B], base_yaw + yaw_fn(t),
                                                pitch_fn(t) if pitch_fn else 0.0)
    return out[:len(x)]


def play(engine, x, tracker, base_yaw, device=None, loop=True, queue_blocks=2, quiet=False):
    """Stream to the sound card until tracker.stop is set."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        raise SystemExit("live playback needs sounddevice (pip install sounddevice; on Linux also "
                         "libportaudio2): %s" % e)
    B, S = engine.B, engine.S
    n = len(x)
    xs = x.astype(np.float32)
    q = queue.Queue(maxsize=queue_blocks)
    stats = dict(xruns=0, late=0, clip=0)

    def renderer():
        pos = 0
        silence = np.zeros((B, 2), np.float32)
        while not tracker.stop.is_set():
            if pos >= n and not loop:
                blk = np.zeros((B, S), np.float32)
            else:
                idx = (np.arange(pos, pos + B)) % n if loop else np.minimum(np.arange(pos, pos + B), n - 1)
                blk = xs[idx]
                if not loop:
                    blk[np.arange(pos, pos + B) >= n] = 0
            pos += B
            yaw, pitch, age = tracker.get_pose()
            t0 = time.perf_counter()
            y = engine.process(blk, base_yaw + yaw, pitch)  # a stale phone just holds its last pose
            c = np.abs(y) > 1.0
            if c.any():
                stats["clip"] += 1
                y = np.clip(y, -1.0, 1.0)
            stats["last_ms"] = 1e3 * (time.perf_counter() - t0)
            while not tracker.stop.is_set():
                try:
                    q.put(y, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if not loop and pos > n + engine.fs * 3:
                tracker.stop.set()

    def cb(outdata, frames, tinfo, status):
        if status:
            stats["xruns"] += 1
        try:
            outdata[:] = q.get_nowait()
        except queue.Empty:
            outdata.fill(0)
            stats["late"] += 1

    th = threading.Thread(target=renderer, daemon=True)
    th.start()
    while q.qsize() < queue_blocks and th.is_alive():
        time.sleep(0.005)
    with sd.OutputStream(samplerate=engine.fs, blocksize=B, channels=2, dtype="float32",
                         device=device, latency="low", callback=cb) as st:
        lat = st.latency + queue_blocks * B / engine.fs
        if not quiet:
            print("audio running: output latency %.0f ms + tracker (wifi) ~10-30 ms" % (lat * 1e3), file=sys.stderr)
        while not tracker.stop.is_set():
            yaw, pitch, age = tracker.get_pose()
            if tracker.pitch_calibrated:
                engine.start_pitch_render()
            if not quiet:
                state = ("no phone" if age == float("inf") else
                         "STALE %.1fs" % age if age > 1.0 else "ok")
                pr = ("  pitch %+4.0f (%d/%d rows)" % (np.rad2deg(pitch), engine.rows_ready, engine.Gp)
                      if engine.Gp > 1 and tracker.pitch_calibrated else "")
                print("\ryaw %+6.1f deg%s  tracker %-10s render %.1f/%.1f ms  late %d xruns %d clip %d   "
                      % (np.rad2deg(yaw), pr, state, stats.get("last_ms", 0), 1e3 * B / engine.fs,
                         stats["late"], stats["xruns"], stats["clip"]), end="", file=sys.stderr)
            time.sleep(0.1)
    th.join(1)
    if not quiet:
        print(file=sys.stderr)
