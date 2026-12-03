"""
Fourier Space Image Interpolation
==================================
Interpolates between two images by lerping their complex Fourier coefficients.

Usage:
    python fourier_interpolate.py <image_a> <image_b> [options]

Options:
    --steps N       Number of interpolation frames (default: 10)
    --output DIR    Output directory (default: ./output_frames)
    --gif           Save animated GIF (output/interpolation.gif)
    --fps N         GIF frames per second (default: 8)
    --magnitude     Also lerp in magnitude/phase space (alternative mode)
    --resize WxH    Resize both images before processing (e.g. 256x256)

Examples:
    python fourier_interpolate.py cat.png dog.png --steps 20 --gif
    python fourier_interpolate.py a.jpg b.jpg --steps 16 --resize 512x512 --gif --fps 12
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


# ── helpers ──────────────────────────────────────────────────────────────────

def load_image(path: str, size: tuple[int, int] | None = None) -> np.ndarray:
    """Load image as float32 array in [0, 1], shape (H, W, C)."""
    img = Image.open(path).convert("RGB")
    if size:
        img = img.resize(size, Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """Clip to [0,1] and convert to uint8."""
    return (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)


def fft2_channel(channel: np.ndarray) -> np.ndarray:
    """2-D FFT of a single channel, returns complex array."""
    return np.fft.fft2(channel)


def ifft2_channel(freq: np.ndarray) -> np.ndarray:
    """Inverse 2-D FFT; returns real-valued channel."""
    return np.fft.ifft2(freq).real


# ── core interpolation ────────────────────────────────────────────────────────

def lerp_complex(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """
    Linear interpolation between two complex arrays.
    Works directly on real & imaginary parts (equivalent to component-wise lerp).
    """
    return a * (1.0 - t) + b * t


def lerp_magnitude_phase(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """
    Alternative: lerp magnitude and phase separately, then reconstruct.
    Phase lerp uses angular interpolation to avoid wrap-around artefacts.
    """
    mag_a, phase_a = np.abs(a), np.angle(a)
    mag_b, phase_b = np.abs(b), np.angle(b)

    # Angular (circular) lerp for phase
    delta = ((phase_b - phase_a) + np.pi) % (2 * np.pi) - np.pi
    phase_t = phase_a + t * delta

    mag_t = mag_a * (1.0 - t) + mag_b * t
    return mag_t * np.exp(1j * phase_t)


def interpolate_frame(
    fft_a: np.ndarray,   # (H, W, 3) complex
    fft_b: np.ndarray,
    t: float,
    mode: str = "complex",
) -> np.ndarray:
    """Return a single interpolated image as float32 (H, W, 3) in [0,1]."""
    result = np.zeros(fft_a.shape[:2] + (3,), dtype=np.float32)
    for c in range(3):
        if mode == "complex":
            freq_t = lerp_complex(fft_a[:, :, c], fft_b[:, :, c], t)
        else:
            freq_t = lerp_magnitude_phase(fft_a[:, :, c], fft_b[:, :, c], t)
        result[:, :, c] = ifft2_channel(freq_t)
    return result


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Interpolate between two images in Fourier space.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("image_a", help="First input image")
    p.add_argument("image_b", help="Second input image")
    p.add_argument("--steps", type=int, default=10, help="Number of frames (default: 10)")
    p.add_argument("--output", default="output_frames", help="Output directory")
    p.add_argument("--gif", action="store_true", help="Save animated GIF")
    p.add_argument("--fps", type=int, default=8, help="GIF frames per second")
    p.add_argument(
        "--magnitude",
        action="store_true",
        help="Use magnitude/phase lerp instead of direct complex lerp",
    )
    p.add_argument(
        "--resize",
        default=None,
        metavar="WxH",
        help="Resize images before processing, e.g. 256x256",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Parse optional resize
    size = None
    if args.resize:
        try:
            w, h = args.resize.lower().split("x")
            size = (int(w), int(h))
        except ValueError:
            sys.exit("--resize must be WxH, e.g. 256x256")

    # Load images
    print(f"Loading '{args.image_a}' …")
    img_a = load_image(args.image_a, size)
    print(f"Loading '{args.image_b}' …")
    img_b = load_image(args.image_b, size)

    if img_a.shape != img_b.shape:
        sys.exit(
            f"Image shapes differ: {img_a.shape} vs {img_b.shape}.\n"
            "Use --resize WxH to force a common size."
        )

    H, W, _ = img_a.shape
    print(f"Image size: {W}×{H}")

    # Pre-compute FFTs (all channels at once)
    print("Computing FFTs …")
    fft_a = np.stack([fft2_channel(img_a[:, :, c]) for c in range(3)], axis=-1)
    fft_b = np.stack([fft2_channel(img_b[:, :, c]) for c in range(3)], axis=-1)

    mode = "magnitude_phase" if args.magnitude else "complex"
    print(f"Interpolation mode: {mode}")

    # Output directory
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_pil = []
    n = args.steps
    print(f"Generating {n} frames …")

    for i in range(n):
        t = i / max(n - 1, 1)
        frame = interpolate_frame(fft_a, fft_b, t, mode=mode)
        pil_frame = Image.fromarray(to_uint8(frame))
        frame_path = out_dir / f"frame_{i:04d}.png"
        pil_frame.save(frame_path)
        frames_pil.append(pil_frame)
        print(f"  [{i+1}/{n}] t={t:.3f}  → {frame_path}")

    # Optionally save GIF
    if args.gif:
        gif_path = out_dir / "interpolation.gif"
        duration_ms = int(1000 / args.fps)
        frames_pil[0].save(
            gif_path,
            save_all=True,
            append_images=frames_pil[1:],
            loop=0,
            duration=duration_ms,
        )
        print(f"\nAnimated GIF saved → {gif_path}")

    print(f"\nDone. {n} frames written to '{out_dir}/'.")


if __name__ == "__main__":
    main()
