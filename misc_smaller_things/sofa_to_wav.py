#!/usr/bin/env python3
"""
sofa_to_wav.py — Convert HRTF data in a SOFA (.sofa) file into .wav file(s).

WHY THIS EXISTS
----------------
A .sofa file is not a single audio clip — it's an HDF5 container holding many
impulse-response measurements, typically one per direction around the
listener's head (e.g. "az=30, el=0" -> a short stereo impulse response).
So "convert to wav" can mean a few different things, all supported here:

  1. List the measurements/directions available in the file
  2. Export ONE measurement (chosen by index, or nearest az/el) to a WAV
  3. Export ALL measurements to individual WAV files in a folder
  4. Convolve an existing mono WAV with one HRTF measurement to produce a
     quick binaural ("spatialized") render

DEPENDENCIES
------------
    pip install h5py numpy soundfile

SOFA files are HDF5 under the hood, so this reads them directly with h5py
instead of relying on the smaller, less-maintained python-sofa packages.

USAGE EXAMPLES
---------------
    # See what's inside the file
    python sofa_to_wav.py mysofa.sofa --list

    # Export measurement #42 to a stereo WAV
    python sofa_to_wav.py mysofa.sofa --index 42 --out hrir_042.wav

    # Export the measurement closest to 30 degrees azimuth, 0 elevation
    python sofa_to_wav.py mysofa.sofa --az 30 --el 0 --out hrir_az30.wav

    # Dump every measurement to WAV files in a folder
    python sofa_to_wav.py mysofa.sofa --all --outdir hrir_wav

    # Spatialize a mono voice recording using the HRTF at az=90, el=0
    python sofa_to_wav.py mysofa.sofa --az 90 --el 0 \
        --convolve voice_mono.wav --out voice_at_90deg.wav
"""

import argparse
import os
import sys

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("Missing dependency. Install it with: pip install h5py")

try:
    import soundfile as sf
except ImportError:
    sys.exit("Missing dependency. Install it with: pip install soundfile")


def load_sofa(path):
    """Read the impulse responses, sample rate, and source positions from a SOFA file."""
    f = h5py.File(path, "r")
    if "Data.IR" not in f:
        f.close()
        raise ValueError(
            "No 'Data.IR' dataset found — this doesn't look like a valid SOFA file."
        )

    ir = f["Data.IR"][:]  # shape: (M measurements, R receivers, N samples)
    fs = float(np.asarray(f["Data.SamplingRate"][:]).flatten()[0])

    positions = None
    if "SourcePosition" in f:
        positions = f["SourcePosition"][:]  # shape: (M, 3) -> [azimuth, elevation, distance]

    f.close()
    return ir, fs, positions


def list_measurements(ir, positions):
    n_meas, n_recv, n_samp = ir.shape
    print(f"{n_meas} measurements, {n_recv} receiver channel(s), {n_samp} samples each\n")
    for i in range(n_meas):
        if positions is not None:
            az, el, dist = positions[i][:3]
            print(f"[{i:6d}]  az={az:8.2f}  el={el:8.2f}  dist={dist:6.3f}")
        else:
            print(f"[{i:6d}]")


def find_nearest(positions, az, el):
    """Index of the measurement whose direction is closest to (az, el), in degrees."""
    az_diff = np.abs(((positions[:, 0] - az) + 180) % 360 - 180)  # wrap-around aware
    el_diff = np.abs(positions[:, 1] - el)
    dist_sq = az_diff**2 + el_diff**2
    return int(np.argmin(dist_sq))


def export_measurement(ir, fs, idx, out_path):
    """Write one measurement's impulse response (all receiver channels) to a WAV file."""
    audio = ir[idx].T  # (samples, channels)
    sf.write(out_path, audio, int(fs))
    print(f"Wrote {out_path}  ({audio.shape[0]} samples, {audio.shape[1]} ch, {fs:.0f} Hz)")


def export_all(ir, fs, positions, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for i in range(ir.shape[0]):
        if positions is not None:
            az, el, _dist = positions[i][:3]
            name = f"hrir_{i:05d}_az{az:.1f}_el{el:.1f}.wav"
        else:
            name = f"hrir_{i:05d}.wav"
        export_measurement(ir, fs, i, os.path.join(out_dir, name))


def convolve_signal(ir, fs, idx, input_wav, out_path):
    """Convolve a mono input signal with one HRTF measurement (simple binaural render)."""
    sig, sig_fs = sf.read(input_wav, always_2d=False)
    if sig_fs != fs:
        raise ValueError(
            f"Input sample rate ({sig_fs} Hz) doesn't match the HRTF sample rate "
            f"({fs:.0f} Hz). Resample the input to {fs:.0f} Hz first."
        )
    if sig.ndim > 1:
        sig = sig.mean(axis=1)  # mix to mono before spatializing

    hrir = ir[idx]  # (channels, samples)
    out_channels = [np.convolve(sig, hrir[r]) for r in range(hrir.shape[0])]
    max_len = max(len(c) for c in out_channels)
    out = np.zeros((max_len, len(out_channels)))
    for r, c in enumerate(out_channels):
        out[: len(c), r] = c

    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = out / peak  # avoid clipping

    sf.write(out_path, out, int(fs))
    print(f"Wrote {out_path}  ({out.shape[0]} samples, {out.shape[1]} ch, {fs:.0f} Hz)")


def main():
    p = argparse.ArgumentParser(
        description="Convert SOFA HRTF data to WAV file(s).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("sofa_file", help="Path to the .sofa file")
    p.add_argument("--list", action="store_true", help="List all measurements and exit")
    p.add_argument("--index", type=int, help="Export a single measurement by index")
    p.add_argument("--az", type=float, help="Target azimuth in degrees (use with --el)")
    p.add_argument("--el", type=float, help="Target elevation in degrees (use with --az)")
    p.add_argument("--all", action="store_true", help="Export every measurement to --outdir")
    p.add_argument("--outdir", default="hrir_wav", help="Output directory for --all")
    p.add_argument("--out", default="output.wav", help="Output WAV path for a single export")
    p.add_argument("--convolve", help="Mono input WAV to convolve with the chosen measurement")
    args = p.parse_args()

    ir, fs, positions = load_sofa(args.sofa_file)

    if args.list:
        list_measurements(ir, positions)
        return

    idx = args.index
    if idx is None and args.az is not None and args.el is not None:
        if positions is None:
            sys.exit("This SOFA file has no SourcePosition data; use --index instead.")
        idx = find_nearest(positions, args.az, args.el)
        print(f"Nearest measurement to az={args.az}, el={args.el} -> index {idx}")

    if args.all:
        export_all(ir, fs, positions, args.outdir)
        return

    if idx is None:
        sys.exit("Specify --index N, or --az/--el, or --all, or --list. See --help.")

    if args.convolve:
        convolve_signal(ir, fs, idx, args.convolve, args.out)
    else:
        export_measurement(ir, fs, idx, args.out)


if __name__ == "__main__":
    main()
