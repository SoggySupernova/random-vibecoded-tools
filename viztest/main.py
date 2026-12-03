#!/usr/bin/env python3

import argparse
import subprocess
import sys

import numpy as np
import pygame
import threading
import time


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MIN_FREQ = 20.0
MAX_FREQ = 20000.0

# Visible spectrum
MIN_WAVELENGTH = 380.0
MAX_WAVELENGTH = 700.0

# FFT
FFT_SIZE = 2048

# Number of horizontal pan bins
DEFAULT_BINS = 96

# Display
WIDTH = 1200
HEIGHT = 600
FPS = 60


# ---------------------------------------------------------------------------
# Wavelength -> RGB
# ---------------------------------------------------------------------------

def wavelength_to_rgb(wavelength):
    """
    Convert visible wavelength in nm to approximate RGB.

    380 nm = violet
    450 nm = blue
    500 nm = cyan/green
    550 nm = green
    600 nm = orange
    700 nm = red
    """

    w = wavelength

    if w < 440:
        r = -(w - 440) / (440 - 380)
        g = 0.0
        b = 1.0

    elif w < 490:
        r = 0.0
        g = (w - 440) / (490 - 440)
        b = 1.0

    elif w < 510:
        r = 0.0
        g = 1.0
        b = -(w - 510) / (510 - 490)

    elif w < 580:
        r = (w - 510) / (580 - 510)
        g = 1.0
        b = 0.0

    elif w < 645:
        r = 1.0
        g = -(w - 645) / (645 - 580)
        b = 0.0

    else:
        r = 1.0
        g = 0.0
        b = 0.0

    # Approximate sensitivity falloff near the edges of human vision.
    if w < 420:
        factor = 0.3 + 0.7 * (w - 380) / (420 - 380)
    elif w > 645:
        factor = 0.3 + 0.7 * (700 - w) / (700 - 645)
    else:
        factor = 1.0

    return np.array([
        r * factor,
        g * factor,
        b * factor
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# PipeWire
# ---------------------------------------------------------------------------

def get_default_sink():
    result = subprocess.run(
        ["pactl", "get-default-sink"],
        capture_output=True,
        text=True,
        check=True
    )

    return result.stdout.strip()


def start_capture(rate):
    sink = get_default_sink()
    monitor = sink + ".monitor"

    print(f"Capturing PipeWire monitor:")
    print(f"  {monitor}")
    print(f"  {rate} Hz stereo s16le")

    return subprocess.Popen(
        [
            "parec",
            "--device", monitor,
            "--format", "s16le",
            "--rate", str(rate),
            "--channels", "2",
            "--latency-msec=20",
            "--raw",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0
    )



class AudioReader:

    def __init__(self, process, fft_size):
        self.process = process
        self.fft_size = fft_size

        self.buffer = np.zeros(
            fft_size * 2,
            dtype=np.int16
        )

        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(
            target=self.read_loop,
            daemon=True
        )

        self.thread.start()

    def read_loop(self):

        bytes_per_block = self.fft_size * 2 * 2

        while self.running:

            data = self.process.stdout.read(bytes_per_block)

            if not data:
                break

            samples = np.frombuffer(
                data,
                dtype=np.int16
            ).copy()

            with self.lock:
                self.buffer = np.roll(self.buffer, -len(samples))
                self.buffer[-len(samples):] = samples

    def get(self):

        with self.lock:
            return self.buffer.copy()

    def stop(self):
        self.running = False

# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------

class PanSpectrumVisualizer:

    def __init__(self, sample_rate, bins):

        self.sample_rate = sample_rate
        self.bins = bins

        self.window = np.hanning(FFT_SIZE).astype(np.float32)

        # Only positive FFT frequencies.
        self.freqs = np.fft.rfftfreq(
            FFT_SIZE,
            1.0 / sample_rate
        )

        # Audio frequencies that we actually care about.
        self.valid = (
            (self.freqs >= MIN_FREQ) &
            (self.freqs <= MAX_FREQ)
        )

        self.valid_indices = np.where(self.valid)[0]
        self.audio_freqs = self.freqs[self.valid]

        # ------------------------------------------------------------------
        # Map audio frequency -> visible wavelength.
        #
        # Audio frequency is logarithmic, so logarithmic interpolation makes
        # the whole audible range correspond naturally to the visual spectrum.
        #
        # 20 Hz  -> 700 nm (red)
        # 20 kHz -> 380 nm (violet)
        # ------------------------------------------------------------------

        log_min = np.log10(MIN_FREQ)
        log_max = np.log10(MAX_FREQ)

        t = (
            np.log10(self.audio_freqs) - log_min
        ) / (log_max - log_min)

        self.wavelengths = (
            MAX_WAVELENGTH +
            t * (MIN_WAVELENGTH - MAX_WAVELENGTH)
        )

        # RGB color associated with every FFT bin.
        self.colors = np.array([
            wavelength_to_rgb(w)
            for w in self.wavelengths
        ])

        # FFT frequency -> pan-bin lookup.
        #
        # pan = -1 -> completely left
        # pan =  0 -> center
        # pan = +1 -> completely right
        self.pan_bin = np.zeros(len(self.audio_freqs), dtype=np.int32)

        # State for temporal smoothing.
        self.display_rgb = np.zeros((bins, 3), dtype=np.float32)
        self.display_energy = np.zeros(bins, dtype=np.float32)

    def process(self, samples):

        left = samples[0::2].astype(np.float32)
        right = samples[1::2].astype(np.float32)

        if len(left) < FFT_SIZE:
            return None

        left = left[-FFT_SIZE:]
        right = right[-FFT_SIZE:]

        left -= np.mean(left)
        right -= np.mean(right)

        left *= self.window
        right *= self.window

        L = np.abs(np.fft.rfft(left))[self.valid]
        R = np.abs(np.fft.rfft(right))[self.valid]

        # Total spectral magnitude
        total = L + R

        pan = np.divide(
            R - L,
            total,
            out=np.zeros_like(total),
            where=total > 1e-12
        )

        indices = (
            (pan + 1.0) * 0.5 * self.bins
        ).astype(np.int32)

        indices = np.clip(indices, 0, self.bins - 1)

        # ------------------------------------------------------------
        # Accumulate each FFT frequency into its pan bin.
        # bincount() is considerably faster than np.add.at().
        # ------------------------------------------------------------

        energy = np.bincount(
            indices,
            weights=total,
            minlength=self.bins
        ).astype(np.float32)

        rgb = np.empty(
            (self.bins, 3),
            dtype=np.float32
        )

        for channel in range(3):
            rgb[:, channel] = np.bincount(
                indices,
                weights=self.colors[:, channel] * total,
                minlength=self.bins
            )

        # Normalize accumulated colors by their total energy.
        normalized_rgb = np.divide(
            rgb,
            energy[:, None],
            out=np.zeros_like(rgb),
            where=energy[:, None] > 1e-12
        )

        # Temporal smoothing
        attack = 0.55
        decay = 0.82

        self.display_energy = np.where(
            energy > self.display_energy,
            self.display_energy * (1.0 - attack) +
                energy * attack,
            self.display_energy * decay
        )

        self.display_rgb = (
            self.display_rgb * 0.75 +
            normalized_rgb * 0.25
        )

        return self.display_rgb, self.display_energy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Pan-positioned wavelength audio visualizer"
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS
    )

    parser.add_argument(
        "--rate",
        type=int,
        default=48000
    )

    args = parser.parse_args()

    pygame.init()

    screen = pygame.display.set_mode(
        (WIDTH, HEIGHT),
        pygame.RESIZABLE
    )

    pygame.display.set_caption(
        "Pan Spectrum — Audio Frequency → Light Wavelength"
    )

    clock = pygame.time.Clock()

    visualizer = PanSpectrumVisualizer(
        args.rate,
        args.bins
    )

    capture = start_capture(args.rate)

    # Number of stereo samples required for one processing block.
    block_bytes = FFT_SIZE * 2 * 2  # 16-bit × stereo

    running = True

    try:

        reader = AudioReader(capture, FFT_SIZE)
        last_process = 0

        while running:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            now = time.perf_counter()
            if now - last_process >= 1 / 60:
                last_process = now

                t0 = time.perf_counter()

                samples = reader.get()

                t1 = time.perf_counter()
                update_count = 0
                update_start = time.perf_counter()
                result = visualizer.process(samples)
                update_count += 1

                elapsed = time.perf_counter() - update_start

                if elapsed >= 1:
                    print(
                        f"audio updates: {update_count}/s"
                    )
                    update_count = 0
                    update_start = time.perf_counter()
                t2 = time.perf_counter()

                if result is not None:
                    rgb, energy = result

            # --------------------------------------------------------------
            # Draw
            # --------------------------------------------------------------

            width, height = screen.get_size()

            screen.fill((5, 5, 7))

            # Normalize bar heights using a logarithmic scale.
            if np.max(energy) > 0:
                max_energy = np.percentile(
                    energy[energy > 0],
                    90
                )

                max_energy = max(max_energy, 1e-6)

                heights = (
                    np.log1p(energy * 0.000001)
                    / np.log(10)
                )

                heights = np.clip(heights, 0, 1)

            else:
                heights = np.zeros(args.bins)

            bar_width = width / args.bins

            for i in range(args.bins):

                h = int(heights[i] * (height - 30))

                if h <= 0:
                    continue

                # Boost saturation/brightness while preserving the
                # accumulated wavelength mixture.
                color = np.clip(
                    rgb[i] * 255.0,
                    0,
                    255
                ).astype(np.uint8)

                x = int(i * bar_width)
                x2 = int((i + 1) * bar_width)

                pygame.draw.rect(
                    screen,
                    tuple(color),
                    (
                        x,
                        height - h,
                        max(1, x2 - x - 1),
                        h
                    )
                )

            # Center line: pan = 0
            pygame.draw.line(
                screen,
                (45, 45, 50),
                (width // 2, 0),
                (width // 2, height),
                1
            )

            pygame.display.flip()

            t3 = time.perf_counter()
            print(
                f"read: {(t1-t0)*1000:.1f} ms | "
                f"process: {(t2-t1)*1000:.1f} ms | "
                f"draw: {(t3-t2)*1000:.1f} ms"
            )

            clock.tick(FPS)

    finally:
        reader.stop()
        capture.terminate()
        capture.wait()

        pygame.quit()


if __name__ == "__main__":
    main()
