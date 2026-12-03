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
    def __init__(self, scene, step_deg=3.0, block=512, big_factor=8, progress=None):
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

        # --- yaw grid of early responses (absolute room yaw), threaded
        grid = np.zeros((self.G, self.S, 2, n_cut), np.float32)
        tasks = [(g, s) for g in range(self.G) for s in range(self.S)]
        done = [0]
        lock = threading.Lock()

        def work(t):
            g, s = t
            l, r, _ = geoms[s].render(g * self.step)
            grid[g, s, 0], grid[g, s, 1] = l[:n_cut], r[:n_cut]
            with lock:
                done[0] += 1
                if progress and done[0] % 8 == 0:
                    progress(done[0], len(tasks))

        import os
        with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1)) as ex:
            list(ex.map(work, tasks))
        if progress:
            progress(len(tasks), len(tasks))
        self.grid_td = grid
        self.tail_td = tail
        P_e = max(1, -(-n_cut // B))
        self.Hearly = np.stack([partition(grid[g], B, P_e) for g in range(self.G)])  # (G,P,S,2,K)
        self.early = PartitionedConvolver(B, self.S, P_e)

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
        self.reset_state()

    def reset_state(self, cur=None):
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

    def process(self, x, head_yaw):
        """x: (B,S) float32 -> (B,2) float32 for a head facing head_yaw (rad, room frame)."""
        B = self.B
        # early path with hysteresis + crossfade
        d = (head_yaw - self.cur * self.step + np.pi) % (2 * np.pi) - np.pi
        tgt = self.cur
        if abs(d) > 0.65 * self.step:
            tgt = self.grid_index(head_yaw)
        self.early.push(x)
        y = self.early.mix(self.Hearly[self.cur])
        if tgt != self.cur:
            y2 = self.early.mix(self.Hearly[tgt])
            w = (0.5 - 0.5 * np.cos(np.pi * (np.arange(B) + 0.5) / B)).astype(np.float32)[:, None]
            y = (1 - w) * y + w * y2
            self.cur = tgt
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
    engine.gain = float(np.sqrt(np.mean(seg ** 2)) / max(np.sqrt(np.mean(y ** 2)), 1e-12))
    return engine.gain


def simulate(engine, x, yaw_fn, base_yaw):
    """Offline block-by-block run of exactly the live code path.
    yaw_fn(t_seconds) -> head yaw delta (rad).  Returns (N,2)."""
    B = engine.B
    n_blocks = -(-len(x) // B)
    xp = np.zeros((n_blocks * B, engine.S), np.float32)
    xp[:len(x)] = x
    out = np.zeros((n_blocks * B, 2), np.float32)
    for i in range(n_blocks):
        t = i * B / engine.fs
        out[i * B:(i + 1) * B] = engine.process(xp[i * B:(i + 1) * B], base_yaw + yaw_fn(t))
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
            yaw, age = tracker.get()
            t0 = time.perf_counter()
            y = engine.process(blk, base_yaw + yaw)  # a stale phone just holds its last yaw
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
            yaw, age = tracker.get()
            if not quiet:
                state = ("no phone" if age == float("inf") else
                         "STALE %.1fs" % age if age > 1.0 else "ok")
                print("\ryaw %+6.1f deg  tracker %-10s render %.1f/%.1f ms  late %d xruns %d clip %d   "
                      % (np.rad2deg(yaw), state, stats.get("last_ms", 0), 1e3 * B / engine.fs,
                         stats["late"], stats["xruns"], stats["clip"]), end="", file=sys.stderr)
            time.sleep(0.1)
    th.join(1)
    if not quiet:
        print(file=sys.stderr)
