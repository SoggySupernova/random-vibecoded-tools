"""
Forward-Only Spectral Blur Reverb
===================================
Based on the Paulstretch algorithm by Paul Nasca (Public Domain).
Modified to be strictly causal: the reverb tail of a moment only appears
AFTER that moment has passed in the dry signal.

v4: Corrected causality direction.

The key insight:
  - Read audio[pos : pos+window]  (analyze a chunk of audio)
  - Place the resulting grain at output[pos+window : pos+2*window]
    (the tail starts AFTER the analyzed chunk ends)

This means: by the time the reverb tail for a note appears in the wet signal,
the note itself has already fully played in the dry signal. No future-leaking,
no pre-ringing, just a clean forward bloom.

v2/v3 fixes also retained:
  - Smooth raised-cosine window onset (no pops)
  - WOLA synthesis window (flat OLA reconstruction)
  - Jittered hop sizes (no tempo-locked periodicity)
  - 87.5% overlap

Usage:
    python forward_blur_reverb.py input.wav output.wav [options]

Options:
    --window SECONDS     Analysis window size in seconds (default: 1.5)
    --blur FLOAT         Phase randomization 0.0-1.0 (default: 0.7)
    --decay FLOAT        Tail decay rate (default: 1.5)
    --mix FLOAT          Wet/dry mix 0.0-1.0 (default: 0.85)
    --wet-only           Output only the wet reverb signal

Install:
    pip install numpy soundfile

Example:
    python forward_blur_reverb.py dry.wav reverb_tail.wav --wet-only --window 1.5 --blur 0.7 --decay 1.5
"""

import numpy as np
import sys
import argparse

try:
    import soundfile as sf
except ImportError:
    print("ERROR: 'soundfile' not installed. Run: pip install soundfile")
    sys.exit(1)


def build_causal_window(size, decay=1.5):
    """
    Right-sided synthesis window: peaks at t=0, decays exponentially forward.

    Applied to the grain AFTER it is placed at pos+window, so it shapes
    how the reverb tail decays into the future from that point.

    - Raised-cosine onset: smooth start, eliminates pop/click
    - Exponential decay: natural reverb tail shape
    - Cosine tail fade: clean truncation
    """
    t = np.linspace(0, 1, size, dtype=np.float64)

    onset_len = max(8, size // 20)
    onset = np.ones(size, dtype=np.float64)
    onset[:onset_len] = 0.5 * (1.0 - np.cos(np.pi * np.arange(onset_len) / onset_len))

    exp_decay = np.exp(-decay * t)

    tail_len = max(8, size // 20)
    tail = np.ones(size, dtype=np.float64)
    tail[-tail_len:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(tail_len) / tail_len))

    window = onset * exp_decay * tail
    window /= (np.max(window) + 1e-10)
    return window.astype(np.float32)


def build_synthesis_window(causal_win, hop):
    """
    WOLA synthesis window for flat overlap-add reconstruction.
    Divides out the overlap-add envelope so gain is perfectly constant.
    """
    size = len(causal_win)
    cw = causal_win.astype(np.float64)

    n_hops = 16
    envelope = np.zeros(size + n_hops * hop, dtype=np.float64)
    for i in range(n_hops):
        envelope[i * hop: i * hop + size] += cw ** 2

    mid = (n_hops // 2) * hop
    env = np.maximum(envelope[mid: mid + size], 1e-8)
    return (cw / env).astype(np.float32)


def forward_blur_reverb(audio, sr, window_sec=1.5, blur=0.7, decay=1.5):
    """
    Strictly causal forward-blur reverb.

    At each position pos:
      1. Read audio[pos : pos+window]          <- analyze this chunk
      2. FFT -> strip phases, keep magnitudes
      3. Assign random phases -> IFFT -> grain
      4. Apply causal synthesis window
      5. Write grain to output[pos+window : pos+2*window]
                                               <- tail starts AFTER the chunk

    The dry signal plays through [pos : pos+window].
    The wet tail for that chunk only begins at pos+window.
    So in a side-by-side comparison: dry note plays, THEN wet tail blooms.
    """
    mono = audio.ndim == 1
    if mono:
        audio = audio[:, np.newaxis]

    n_samples, n_channels = audio.shape

    window_size = int(window_sec * sr)
    window_size = int(2 ** np.round(np.log2(window_size)))
    window_size = max(512, window_size)

    base_hop = window_size // 8  # 87.5% overlap

    # Hann window for analysis (shapes which frequencies matter most in the chunk)
    analysis_win = np.hanning(window_size).astype(np.float32)
    causal_win   = build_causal_window(window_size, decay)
    synth_win    = build_synthesis_window(causal_win, base_hop)

    # Output is longer: input + one window delay + one window tail
    out_length = n_samples + 2 * window_size
    output = np.zeros((out_length, n_channels), dtype=np.float32)

    rng = np.random.default_rng(seed=42)

    pos = 0
    while pos < n_samples:
        # Jitter hop to prevent tempo-locked periodicity
        jitter = int(rng.integers(-base_hop // 7, base_hop // 7 + 1))
        hop = max(base_hop // 2, base_hop + jitter)

        # Read the current chunk (present/future relative to pos)
        chunk = np.zeros((window_size, n_channels), dtype=np.float32)
        src_end = min(pos + window_size, n_samples)
        chunk[:src_end - pos] = audio[pos:src_end]

        for ch in range(n_channels):
            # Analyze: Hann-windowed FFT
            frame    = chunk[:, ch] * analysis_win
            spectrum = np.fft.rfft(frame)
            mags     = np.abs(spectrum)

            # Phase randomization
            orig_ph = np.angle(spectrum)
            rand_ph = rng.uniform(-np.pi, np.pi, mags.shape)
            new_ph  = (1.0 - blur) * orig_ph + blur * rand_ph

            # Synthesize grain
            grain = np.fft.irfft(mags * np.exp(1j * new_ph), n=window_size).astype(np.float32)
            grain *= synth_win

            # Place grain AFTER the analyzed chunk: output position = pos + window_size
            # This is the causality guarantee: the tail starts only after the
            # source audio has fully played through.
            grain_pos = pos + window_size
            out_end   = min(grain_pos + window_size, out_length)
            output[grain_pos:out_end, ch] += grain[:out_end - grain_pos]

        pos += hop

    if mono:
        output = output[:, 0]

    return output


def process(input_path, output_path, window_sec=1.5, blur=0.7, mix=0.85,
            decay=1.5, include_dry=True):
    print(f"Loading: {input_path}")
    audio, sr = sf.read(input_path, dtype='float32')
    print(f"  {sr} Hz  |  {len(audio)/sr:.2f}s  |  "
          f"{1 if audio.ndim == 1 else audio.shape[1]}ch")
    print(f"Processing: window={window_sec}s  blur={blur}  decay={decay}  mix={mix}")

    wet = forward_blur_reverb(audio, sr, window_sec=window_sec, blur=blur, decay=decay)

    # wet is delayed by one window relative to dry, and has a tail after
    ws = int(2 ** round(np.log2(int(window_sec * sr))))
    tail_samples = ws + ws
    target_len   = len(audio) + tail_samples

    pad = (0, tail_samples) if audio.ndim == 1 else ((0, tail_samples), (0, 0))
    dry_padded = np.pad(audio, pad)

    if len(wet) < target_len:
        p = target_len - len(wet)
        wet = np.pad(wet, (0, p) if wet.ndim == 1 else ((0, p), (0, 0)))
    else:
        wet = wet[:target_len]

    result = ((1.0 - mix) * dry_padded + mix * wet) if include_dry else wet

    peak = np.max(np.abs(result))
    if peak > 0.98:
        result *= 0.98 / peak
        print(f"  Normalized (peak was {peak:.3f})")

    sf.write(output_path, result, sr)
    print(f"Done -> {output_path}  ({len(result)/sr:.2f}s)")


def window_size_from_sec(window_sec, sr):
    ws = int(window_sec * sr)
    return int(2 ** np.round(np.log2(ws)))


def main():
    parser = argparse.ArgumentParser(
        description="Forward-only spectral blur reverb v4 -- strictly causal"
    )
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--window", type=float, default=1.5)
    parser.add_argument("--blur",   type=float, default=0.7)
    parser.add_argument("--mix",    type=float, default=0.85)
    parser.add_argument("--decay",  type=float, default=1.5)
    parser.add_argument("--wet-only", action="store_true")
    args = parser.parse_args()

    process(args.input, args.output,
            window_sec=args.window, blur=args.blur, mix=args.mix,
            decay=args.decay, include_dry=not args.wet_only)


if __name__ == "__main__":
    main()
