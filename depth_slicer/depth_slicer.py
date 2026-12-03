#!/usr/bin/env python3
"""
depth_slicer.py - turn one image into depth-ordered RGBA slices plus a mouse-driven parallax viewer.

Pipeline
  1. Estimate a depth map (Depth Anything 3 "DA3MONO-LARGE" by default, Depth Anything V2 as fallback,
     or bring your own depth map with --depth-map).
  2. Convert depth to "nearness" in [0, 1] (1 = closest to the camera) and cut it into N slices.
  3. For every slice:
       - pixels FURTHER away than the slice  -> transparent
       - pixels IN FRONT of the slice        -> removed and inpainted (from the slice and everything behind it),
                                                but only within --reveal-margin of the slice, since that is
                                                all parallax can ever uncover; the rest stays transparent
     the furthest layer is filled everywhere and acts as an opaque base.
  4. Save each slice as slice_XX.png (RGBA, 00 = furthest), plus depth.png and manifest.json.
  5. Write viewer.html: all slices stacked, shifted by cursor position for a parallax effect
     (there is also an exploded 3D view that shows the slices as separate planes).

Usage
  python depth_slicer.py photo.jpg
  python depth_slicer.py photo.jpg -n 10 --inpaint lama --open
  python depth_slicer.py photo.jpg --depth-map my_depth.png      # skip the model entirely
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


# ============================================================================ depth estimation
def pick_device(name: str) -> str:
    import torch

    if name and name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def depth_da3(rgb: np.ndarray, device: str, model_id: str, linear: bool) -> np.ndarray:
    """Depth Anything 3 monocular model. It predicts *depth* (large = far), so we convert to nearness."""
    import torch
    from depth_anything_3.api import DepthAnything3  # pip install depth-anything-3 (see README of the repo)

    h, w = rgb.shape[:2]
    model = DepthAnything3.from_pretrained(model_id).to(device=torch.device(device))
    if hasattr(model, "eval"):
        model.eval()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "input.png"
        Image.fromarray(rgb).save(path)
        pred = model.inference([str(path)])
    depth = np.asarray(pred.depth[0], dtype=np.float32)
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
    depth = np.maximum(depth, 1e-6)
    # 1/depth is proportional to parallax, which is what we care about. --linear-depth uses -depth instead.
    return -depth if linear else 1.0 / depth


def depth_da2(rgb: np.ndarray, device: str, model_id: str) -> np.ndarray:
    """Depth Anything V2 via transformers. It outputs relative disparity (large = near)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    h, w = rgb.shape[:2]
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs).predicted_depth
    out = F.interpolate(out.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False)
    return out[0, 0].cpu().numpy().astype(np.float32)


def load_depth_file(path: str, far_is_bright: bool, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(path)
    if img.mode not in ("I;16", "I", "F"):
        img = img.convert("L")
    arr = np.asarray(img).astype(np.float32)
    arr = cv2.resize(arr, size, interpolation=cv2.INTER_CUBIC)
    return -arr if far_is_bright else arr


def snap_depth_edges(near: np.ndarray, rgb: np.ndarray, radius: int, thresh: float, iters: int = 2) -> np.ndarray:
    """Turn soft depth ramps into steps, deciding each edge pixel's side by colour similarity.

    Depth models return blurry depth around thin structures (masts, rigging, hair, branches), so those
    pixels get in-between values and end up scattered over many slices, each shifting by a different amount;
    stacked, they smear. Here every pixel in a depth transition is assigned the nearer or farther depth of its
    neighbourhood, whichever side it looks more like, so a thin line keeps the depth of the thing it belongs to.
    """
    if radius <= 0:
        return near
    ksz = (2 * radius + 1, 2 * radius + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksz)
    img = rgb.astype(np.float32)
    for _ in range(iters):
        dmin, dmax = cv2.erode(near, kernel), cv2.dilate(near, kernel)
        edge = (dmax - dmin) > thresh
        if not edge.any():
            break
        hi = (near >= 0.5 * (dmin + dmax)).astype(np.float32)
        lo = 1.0 - hi

        def side_mean(m):
            num = cv2.blur(img * m[..., None], ksz)
            den = np.maximum(cv2.blur(m, ksz), 1e-4)[..., None]
            return num / den

        d_hi = ((img - side_mean(hi)) ** 2).sum(-1)
        d_lo = ((img - side_mean(lo)) ** 2).sum(-1)
        snapped = np.where(d_hi <= d_lo, dmax, dmin)
        near = np.where(edge, snapped, near).astype(np.float32)
    return near


def estimate_nearness(rgb: np.ndarray, args) -> np.ndarray:
    h, w = rgb.shape[:2]
    if args.depth_map:
        near = load_depth_file(args.depth_map, args.depth_map_far_bright, (w, h))
    else:
        device = pick_device(args.device)
        print(f"[depth] device={device} model={args.model}")
        near = None
        if args.model in ("auto", "da3"):
            try:
                mid = args.model_id or "depth-anything/DA3MONO-LARGE"
                near = depth_da3(rgb, device, mid, args.linear_depth)
                print(f"[depth] Depth Anything 3 ({mid})")
            except Exception as e:  # noqa: BLE001
                if args.model == "da3":
                    raise
                print(f"[depth] Depth Anything 3 unavailable ({type(e).__name__}: {e}); falling back to V2")
        if near is None:
            # NB: only the Small checkpoint is Apache-2.0; Base/Large are CC-BY-NC.
            mid = args.model_id if (args.model_id and args.model == "da2") else "depth-anything/Depth-Anything-V2-Large-hf"
            near = depth_da2(rgb, device, mid)
            print(f"[depth] Depth Anything V2 ({mid})")

    lo, hi = np.percentile(near, (1, 99))
    near = np.clip((near - lo) / max(hi - lo, 1e-8), 0, 1).astype(np.float32)
    if args.invert:
        near = 1.0 - near
    if not args.no_depth_smooth:
        near = cv2.bilateralFilter(near, 9, 0.1, 7)
    snap = args.edge_snap if args.edge_snap is not None else max(2, round(0.004 * max(h, w)))
    if snap > 0:
        near = snap_depth_edges(near, rgb, snap, args.edge_snap_thresh)
    return near


# ============================================================================ slicing
def slice_edges(near: np.ndarray, n: int, mode: str, min_cov: float) -> np.ndarray:
    """Return sorted boundaries; slice i covers [edges[i], edges[i+1]). Tiny slices are merged away."""
    if mode == "uniform":
        edges = np.linspace(0.0, 1.0, n + 1)
    else:  # quantile: every slice gets roughly the same number of pixels
        edges = np.quantile(near, np.linspace(0.0, 1.0, n + 1))
    edges = np.unique(np.round(edges, 5))
    edges[0], edges[-1] = -np.inf, np.inf
    total = near.size
    while len(edges) > 2:
        counts, _ = np.histogram(near, bins=edges)
        small = counts < min_cov * total
        if not small.any():
            break
        i = int(np.argmin(counts))
        # merge slice i into its smaller neighbour by removing one shared boundary
        if i == 0:
            drop = 1
        elif i == len(counts) - 1:
            drop = i
        else:
            drop = i if counts[i - 1] <= counts[i + 1] else i + 1
        edges = np.delete(edges, drop)
    return edges


# ============================================================================ inpainting
_LAMA = None


def _inpaint_backend(img: np.ndarray, hole: np.ndarray, method: str, radius: int) -> np.ndarray:
    global _LAMA
    if method == "lama":
        if _LAMA is None:
            from simple_lama_inpainting import SimpleLama  # pip install simple-lama-inpainting

            _LAMA = SimpleLama()
        res = _LAMA(Image.fromarray(img), Image.fromarray(hole.astype(np.uint8) * 255))
        res = np.asarray(res.convert("RGB"))
        if res.shape[:2] != img.shape[:2]:
            res = cv2.resize(res, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        return res
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    return cv2.inpaint(img, hole.astype(np.uint8) * 255, radius, flag)


def inpaint(rgb: np.ndarray, hole: np.ndarray, method: str, radius: int, max_side: int) -> np.ndarray:
    """Fill `hole` (bool mask) using only the pixels outside it. Works at reduced size for speed."""
    h, w = hole.shape
    if hole.all():
        return rgb
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(hole.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    else:
        small, mask = rgb, hole
    filled = _inpaint_backend(small, mask, method, radius)
    if s < 1.0:
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    return filled


def build_layer(rgb, near, lo, hi, args, grow, margin_px, first) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb, alpha) for the slice whose nearness range is [lo, hi).

    own    = pixels in this slice
    behind = pixels further away      -> transparent (lower layers draw them)
    front  = pixels nearer            -> removed; only the part that parallax could ever uncover is filled

    The fill is built from EVERY non-front pixel (the slice plus everything behind it), so a slice that
    contains only a few scattered pixels (a flag, a bird) can't hijack the colour of its fill.
    Away from the slice (> margin_px) nothing could be revealed, so those pixels stay transparent instead
    of becoming a large blurry sheet. The first (furthest) layer is the safety base: filled everywhere, opaque.
    """
    behind = near < lo
    front = near >= hi
    own = ~(behind | front)
    out = rgb.copy()

    full = first or margin_px <= 0
    visible = ~behind if full else own.copy()

    if front.any():
        if grow > 0:
            # Shave the mixed-colour halo only around REAL depth jumps. Between neighbouring slices of a
            # smooth gradient there is no halo, and dilating there would eat thin slices completely.
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
            jump = near >= hi + args.grow_gap
            front_grown = (front | (cv2.dilate(jump.astype(np.uint8), k) > 0)) & ~behind
        else:
            front_grown = front

        if full:
            zone = unknown = front_grown
        else:
            # A nearer layer is displaced relative to this one by at most (1 - depth) * max_shift, so layers
            # close to the camera need a much smaller reveal zone than layers at the back.
            d_own = float(np.median(near[own])) if own.any() else 0.5
            m = margin_px * max(0.1, 1.0 - d_own)
            # distance (px) from every pixel to the nearest pixel of this slice
            dist = cv2.distanceTransform(np.where(own, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
            zone = front_grown & (dist <= m)  # the part we keep (revealable)
            # inpaint a wider band than we keep, so nearer-object colours can't creep into the kept part
            unknown = front_grown & (dist <= 2 * m)
            visible |= zone

        if unknown.any():
            filled = inpaint(rgb, unknown, args.inpaint, args.inpaint_radius, args.inpaint_max_side)
            out[zone] = filled[zone]

    if first:
        alpha = np.ones(near.shape, np.float32)
    else:
        if args.erode > 0:  # shave the mixed-colour halo off the edge facing the background
            ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.erode + 1, 2 * args.erode + 1))
            visible = cv2.erode(visible.astype(np.uint8), ek) > 0
        alpha = visible.astype(np.float32)
        if args.feather > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), args.feather)
    return out, alpha


# ============================================================================ viewer
VIEWER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Depth Parallax</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: #0d0e11; color: #e6e6e9; overflow: hidden;
    font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; user-select: none; touch-action: none; }
  #stage { position: absolute; left: 50%; top: 50%; perspective: 2800px; overflow: hidden; background: #000; }
  #stage.explode { overflow: visible; background: transparent; }
  #scene { position: absolute; inset: 0; transform-style: preserve-3d; }
  .layer { position: absolute; pointer-events: none; will-change: transform; -webkit-user-drag: none; }
  .explode.outlines .layer { outline: 1px solid rgba(255,255,255,.3); }
  #panel { position: fixed; left: 12px; bottom: 12px; width: 260px; padding: 10px 12px; border-radius: 10px;
    background: rgba(20,21,26,.82); backdrop-filter: blur(8px); border: 1px solid rgba(255,255,255,.08); }
  #panel .head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  #panel button { background: none; border: 1px solid rgba(255,255,255,.2); color: inherit; border-radius: 6px;
    width: 24px; height: 24px; cursor: pointer; }
  #panel .row { display: grid; grid-template-columns: 92px 1fr; align-items: center; gap: 8px; margin: 4px 0; }
  #panel .chk { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
  #panel input[type=range] { width: 100%; }
  #layers { margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px 10px; max-height: 80px; overflow: auto; }
  #layers label { display: flex; align-items: center; gap: 4px; }
  .hint { opacity: .55; margin-top: 6px; font-size: 11px; }
  #panel.min #body { display: none; }
</style>
</head>
<body>
<div id="stage"><div id="scene"></div></div>
<div id="panel">
  <div class="head"><b>Depth parallax</b><button id="toggle" title="Show / hide controls">&ndash;</button></div>
  <div id="body">
    <div class="row"><span>Strength</span><input id="strength" type="range" min="0" max="12" step="0.1" value="3.5"></div>
    <div class="row"><span>Focus plane</span><input id="focus" type="range" min="0" max="1" step="0.01" value="0.5"></div>
    <div class="row"><span>Responsiveness</span><input id="smooth" type="range" min="0.02" max="0.4" step="0.01" value="0.12"></div>
    <div class="row"><span>Layer spacing</span><input id="spacing" type="range" min="0.05" max="2" step="0.05" value="0.4"></div>
    <label class="chk"><input id="sway" type="checkbox"> Auto-sway when idle</label>
    <label class="chk"><input id="invert" type="checkbox"> Invert direction</label>
    <label class="chk"><input id="explode" type="checkbox"> Exploded 3D view</label>
    <div id="layers"></div>
    <div class="hint">Move the cursor (or drag on touch). Toggle layers to inspect each slice.</div>
  </div>
</div>
<script type="application/json" id="manifest">__MANIFEST_JSON__</script>
<script>
(() => {
  const M = JSON.parse(document.getElementById('manifest').textContent);
  const $ = id => document.getElementById(id);
  const stage = $('stage'), scene = $('scene');
  const ui = { strength: $('strength'), focus: $('focus'), smooth: $('smooth'), spacing: $('spacing'),
               sway: $('sway'), invert: $('invert'), explode: $('explode') };
  ui.sway.checked = !matchMedia('(prefers-reduced-motion: reduce)').matches;

  // layers are ordered back (00) to front; later DOM elements paint on top
  const layers = M.layers.map((L, i) => {
    const el = new Image();
    el.className = 'layer'; el.alt = ''; el.draggable = false; el.src = L.src;
    // layers are cropped to their visible area: place by offset, but scale/rotate about the STAGE centre
    Object.assign(el.style, {
      left: L.x / M.width * 100 + '%', top: L.y / M.height * 100 + '%',
      width: L.w / M.width * 100 + '%', height: L.h / M.height * 100 + '%',
      transformOrigin: (M.width / 2 - L.x) / L.w * 100 + '% ' + (M.height / 2 - L.y) / L.h * 100 + '%' });
    scene.appendChild(el);
    const lab = document.createElement('label');
    lab.innerHTML = '<input type="checkbox" checked> ' + String(i).padStart(2, '0');
    lab.firstChild.addEventListener('change', e => { el.style.display = e.target.checked ? '' : 'none'; });
    $('layers').appendChild(lab);
    return { el, d: L.depth };
  });

  let stageW = 1, stageH = 1;
  function fit() {
    const k = (ui.explode.checked ? 0.7 : 1) * Math.min(innerWidth / M.width, innerHeight / M.height);
    stageW = M.width * k; stageH = M.height * k;
    Object.assign(stage.style, { width: stageW + 'px', height: stageH + 'px',
                                 marginLeft: -stageW / 2 + 'px', marginTop: -stageH / 2 + 'px' });
  }
  // draw per-layer outlines only when there are few layers; with ~100 they merge into a white wall
  stage.classList.toggle('outlines', layers.length <= 24);
  ui.explode.addEventListener('change', () => { stage.classList.toggle('explode', ui.explode.checked); fit(); });
  addEventListener('resize', fit); fit();
  $('toggle').addEventListener('click', () => $('panel').classList.toggle('min'));

  const target = { x: 0, y: 0 }, cur = { x: 0, y: 0 };
  let lastMove = -1e9;
  addEventListener('pointermove', e => {
    if (e.target.closest && e.target.closest('#panel')) return;
    target.x = Math.max(-1, Math.min(1, (e.clientX / innerWidth) * 2 - 1));
    target.y = Math.max(-1, Math.min(1, (e.clientY / innerHeight) * 2 - 1));
    lastMove = performance.now();
  });
  document.documentElement.addEventListener('mouseleave', () => { target.x = target.y = 0; lastMove = performance.now(); });

  let prev = performance.now();
  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - prev) / 1000); prev = now;
    if (ui.sway.checked && now - lastMove > 2500) {
      target.x = Math.sin(now / 1700) * 0.7; target.y = Math.cos(now / 2300) * 0.45;
    }
    const f = 1 - Math.pow(1 - parseFloat(ui.smooth.value), dt * 60);
    cur.x += (target.x - cur.x) * f; cur.y += (target.y - cur.y) * f;

    const pivot = parseFloat(ui.focus.value);
    const sgn = ui.invert.checked ? -1 : 1;

    if (ui.explode.checked) {
      const sp = parseFloat(ui.spacing.value) * stageW;
      // neutral pose (cursor centred) is straight-on; the cursor tilts the stack gently from there
      scene.style.transform = `rotateX(${(-cur.y * 14).toFixed(2)}deg) rotateY(${(cur.x * 24).toFixed(2)}deg)`;
      for (const l of layers) l.el.style.transform = `translateZ(${((l.d - 0.5) * sp).toFixed(1)}px)`;
    } else {
      const amt = parseFloat(ui.strength.value) / 100 * stageW;   // px of shift per unit of nearness
      let maxK = 0; for (const l of layers) maxK = Math.max(maxK, Math.abs(l.d - pivot));
      const over = 1 + 2 * amt * maxK / Math.min(stageW, stageH);   // overscan so edges never show
      scene.style.transform = 'none';
      for (const l of layers) {
        const k = (l.d - pivot) * sgn;
        l.el.style.transform = `translate3d(${(-cur.x * k * amt).toFixed(2)}px,${(-cur.y * k * amt).toFixed(2)}px,0) scale(${over.toFixed(4)})`;
      }
    }
  }
  requestAnimationFrame(frame);
})();
</script>
</body>
</html>
"""


def write_viewer(out_dir: Path, manifest: dict, embed: bool) -> Path:
    """The viewer uses copies of the slices cropped to their visible area. Most layers are thin ribbons, and
    ~100 full-size textures can exhaust browser/GPU memory, which makes layers silently disappear."""
    layers = []
    crop_dir = out_dir / "viewer_layers"
    for L in manifest["layers"]:
        entry = dict(L)
        im = Image.open(out_dir / L["file"]).convert("RGBA")
        bbox = im.getchannel("A").point(lambda v: 255 if v else 0).getbbox() or (0, 0, 1, 1)
        crop = im.crop(bbox)
        entry.update(x=bbox[0], y=bbox[1], w=bbox[2] - bbox[0], h=bbox[3] - bbox[1])
        if embed:
            buf = io.BytesIO()
            crop.save(buf, "PNG")
            entry["src"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        else:
            crop_dir.mkdir(exist_ok=True)
            crop.save(crop_dir / L["file"])
            entry["src"] = f"viewer_layers/{L['file']}"
        layers.append(entry)
    payload = json.dumps({"width": manifest["width"], "height": manifest["height"], "layers": layers})
    html = VIEWER_HTML.replace("__MANIFEST_JSON__", payload.replace("</", "<\\/"))
    path = out_dir / "viewer.html"
    path.write_text(html, encoding="utf-8")
    return path


# ============================================================================ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Image -> depth map -> inpainted depth slices -> parallax viewer.")
    p.add_argument("image", help="input image")
    p.add_argument("-o", "--output", help="output directory (default: <image>_slices)")
    p.add_argument("-n", "--slices", type=int, default=8, help="number of depth slices (default 8)")
    p.add_argument("--spacing", choices=["quantile", "uniform"], default="quantile",
                   help="quantile: equal pixel count per slice; uniform: equal nearness range")
    p.add_argument("--max-size", type=int, default=1600, help="downscale so the longest side is at most this (default 1600)")

    g = p.add_argument_group("depth")
    g.add_argument("--model", choices=["auto", "da3", "da2"], default="auto",
                   help="auto = Depth Anything 3, falling back to V2 (default)")
    g.add_argument("--model-id", help="override the Hugging Face model id")
    g.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    g.add_argument("--depth-map", help="use this grayscale depth image instead of running a model (bright = near)")
    g.add_argument("--depth-map-far-bright", action="store_true", help="--depth-map is bright for FAR pixels")
    g.add_argument("--invert", action="store_true", help="flip the estimated depth if near/far came out reversed")
    g.add_argument("--linear-depth", action="store_true", help="DA3 only: use -depth instead of 1/depth as nearness")
    g.add_argument("--no-depth-smooth", action="store_true", help="skip the edge-preserving depth smoothing")
    g.add_argument("--edge-snap", type=int, default=None,
                   help="px radius for snapping soft depth edges to steps, which stops thin structures smearing "
                        "across layers (default ~0.4%% of image size; 0 = off)")
    g.add_argument("--edge-snap-thresh", type=float, default=0.05,
                   help="only snap where depth changes by more than this within the radius (default 0.05)")

    g = p.add_argument_group("slices")
    g.add_argument("--min-coverage", type=float, default=0.01,
                   help="merge slices covering less than this fraction of the image (default 0.01)")
    g.add_argument("--grow", type=int, default=None,
                   help="px to grow the inpainted region around nearer objects (default ~0.4%% of image size)")
    g.add_argument("--grow-gap", type=float, default=0.08,
                   help="--grow only applies around depth jumps larger than this (nearness units, default 0.08)")
    g.add_argument("--erode", type=int, default=1, help="px to erode each slice's back edge (removes halos; default 1)")
    g.add_argument("--feather", type=float, default=1.0, help="gaussian sigma for slice edge alpha (default 1.0)")
    g.add_argument("--inpaint", choices=["telea", "ns", "lama"], default="telea",
                   help="inpainting backend; lama needs `pip install simple-lama-inpainting` (default telea)")
    g.add_argument("--inpaint-radius", type=int, default=5, help="radius for telea / ns (default 5)")
    g.add_argument("--reveal-margin", type=float, default=0.06,
                   help="how far (fraction of the longest side) the rearmost layers extend past their own pixels "
                        "with inpainted content (nearer layers need proportionally less). Should cover the largest "
                        "parallax shift you plan to use; 0.06 suits viewer strength up to ~6, 0.12 for the full "
                        "slider. Smaller = fewer fill artifacts. 0 = fill everything (huge, blurry files). Default 0.06")
    g.add_argument("--inpaint-max-side", type=int, default=1024,
                   help="inpaint at this longest-side resolution and upsample the fill (default 1024)")

    g = p.add_argument_group("output")
    g.add_argument("--no-embed", action="store_true", help="viewer.html references slice files instead of embedding them")
    g.add_argument("--open", action="store_true", help="open viewer.html in the default browser when done")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    src = Path(args.image)
    out_dir = Path(args.output) if args.output else src.with_name(src.stem + "_slices")
    out_dir.mkdir(parents=True, exist_ok=True)

    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    if max(img.size) > args.max_size:
        s = args.max_size / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    rgb = np.asarray(img).copy()
    h, w = rgb.shape[:2]
    print(f"[input] {src.name} -> working size {w}x{h}")

    t0 = time.time()
    near = estimate_nearness(rgb, args)
    Image.fromarray((near * 65535).astype(np.uint16)).save(out_dir / "depth.png")  # 16-bit, bright = near
    img.save(out_dir / "original.png")
    print(f"[depth] done in {time.time() - t0:.1f}s")

    edges = slice_edges(near, args.slices, args.spacing, args.min_coverage)
    n = len(edges) - 1
    if n != args.slices:
        print(f"[slice] using {n} slices (requested {args.slices}; some were merged or collapsed)")
    grow = args.grow if args.grow is not None else max(2, round(0.004 * max(h, w)))
    margin_px = args.reveal_margin * max(h, w)

    layers = []
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        own = (near >= lo) & (near < hi)
        t1 = time.time()
        layer_rgb, alpha = build_layer(rgb, near, lo, hi, args, grow, margin_px, first=(i == 0))
        alpha8 = np.round(alpha * 255).astype(np.uint8)
        layer_rgb[alpha8 == 0] = 0  # don't store colour under fully transparent pixels (huge PNG savings)
        rgba = np.dstack([layer_rgb, alpha8])
        fname = f"slice_{i:02d}.png"
        Image.fromarray(rgba, "RGBA").save(out_dir / fname)
        depth_value = float(np.median(near[own])) if own.any() else 0.5
        layers.append({
            "index": i, "file": fname, "depth": round(depth_value, 4),
            "near_min": None if np.isinf(lo) else round(float(lo), 4),
            "near_max": None if np.isinf(hi) else round(float(hi), 4),
            "coverage": round(float(own.mean()), 4),
        })
        print(f"[slice {i + 1}/{n}] nearness {depth_value:.2f}  own-coverage {own.mean() * 100:4.1f}%  ({time.time() - t1:.1f}s)")

    manifest = {"source": src.name, "width": w, "height": h, "order": "back_to_front", "layers": layers}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    viewer = write_viewer(out_dir, manifest, embed=not args.no_embed)

    print(f"\nDone. Output in {out_dir}/")
    print(f"  slices : slice_00.png (furthest) ... slice_{n - 1:02d}.png (nearest)")
    print(f"  viewer : {viewer}")
    if args.open:
        webbrowser.open(viewer.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
