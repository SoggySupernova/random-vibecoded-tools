#!/usr/bin/env python3
"""
findphone — find nearby Bluetooth devices by signal strength (Linux/BlueZ).

    findphone                 survey mode: every nearby Bluetooth device, by signal
    findphone device          hunt mode: track one device by name (case-insensitive)
    findphone --list          paired devices and their addresses
    findphone iphone --sound  hunt mode with parking-sensor clicks
    findphone --redact ...    mask addresses / names while recording your screen

See README.md for the full explanation of what's being measured and why.
(Actuallt odesn't exist sorry)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

try:
    from bleak import BleakScanner
    from bleak.backends.device import BLEDevice
    from bleak.backends.scanner import AdvertisementData
except ImportError:
    sys.exit(
        "This needs bleak: pip install --break-system-packages -r requirements.txt"
    )


MAC_RE = re.compile(r"([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}")


# --------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------

FADE_HOLD = 0.4
FADE_SPAN = 6.0

FRESH_RGB = (120, 220, 150)
STALE_RGB = (70, 72, 78)

COLOR_ENABLED = sys.stdout.isatty()
STALE_AFTER = FADE_HOLD + FADE_SPAN


def dbm_bar(rssi: float | None, width: int = 20) -> str:
    """Render an RSSI value as a simple ASCII bar."""

    if rssi is None:
        return "-" * width

    lo, hi = -95, -30
    frac = max(0.0, min(1.0, (rssi - lo) / (hi - lo)))
    filled = int(round(frac * width))

    return "[" + "#" * filled + "-" * (width - filled) + "]"


def age_color(age: float) -> tuple[int, int, int]:
    """Interpolate from fresh to stale display color."""

    if age <= FADE_HOLD:
        return FRESH_RGB

    t = min((age - FADE_HOLD) / FADE_SPAN, 1.0)
    t_eased = t ** 0.6

    return tuple(
        int(round(f + (s - f) * t_eased))
        for f, s in zip(FRESH_RGB, STALE_RGB)
    )


def fade(text: str, age: float) -> str:
    """Apply age-based ANSI color when running in a terminal."""

    if not COLOR_ENABLED:
        return text

    r, g, b = age_color(age)

    return f"\033[38;2;{r};{g};{b}m{text}\033[0m"


def age_str(age: float) -> str:
    if age < 1.0:
        return f"{age * 1000:.0f}ms ago"

    if age < 60:
        return f"{age:.1f}s ago"

    return f"{age / 60:.1f}m ago"


def rough_meaning(rssi: float | None) -> str:
    if rssi is None:
        return "no signal"

    if rssi >= -45:
        return "arm's reach"

    if rssi >= -60:
        return "same table"

    if rssi >= -72:
        return "same room"

    if rssi >= -85:
        return "far, or behind cover"

    return "very far, or shielded"


# --------------------------------------------------------------------------
# Device information
# --------------------------------------------------------------------------

class Redactor:
    """Stable-per-run pseudonyms for addresses/names."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._nonce = str(time.time_ns())
        self._labels: dict[str, str] = {}

    def _label_for(self, key: str) -> str:
        if key not in self._labels:
            digest = hashlib.sha256(
                (self._nonce + key).encode()
            ).hexdigest()[:6]

            self._labels[key] = f"dev-{digest}"

        return self._labels[key]

    def address(self, addr: str) -> str:
        if not self.enabled:
            return addr

        return self._label_for(addr)

    def name(self, addr: str, name: str, kind: str) -> str:
        if not self.enabled:
            return name

        return kind


@dataclass
class Reading:
    address: str
    name: str | None
    rssi: float
    kind: str
    last_update: float = field(default_factory=time.monotonic)
    sample_count: int = 0


def bluez_device_names() -> dict[str, str]:
    """
    Get device names known by BlueZ.

    Returns:
        {lowercase MAC address: device name}
    """

    if not shutil.which("bluetoothctl"):
        return {}

    try:
        out = subprocess.run(
            ["bluetoothctl", "devices"],
            capture_output=True,
            text=True,
            timeout=2,
        )

    except (subprocess.TimeoutExpired, FileNotFoundError):
        return {}

    names: dict[str, str] = {}

    for line in out.stdout.splitlines():
        match = re.match(
            r"Device\s+([0-9A-Fa-f:]{17})\s+(.*)",
            line.strip(),
        )

        if match and match.group(2).strip():
            address = match.group(1).lower()
            name = match.group(2).strip()

            names[address] = name

    return names


def format_paired_devices() -> list[tuple[str, str]]:
    """Return [(address, name), ...] for paired devices."""

    if not shutil.which("bluetoothctl"):
        sys.exit("bluetoothctl not found — is bluez installed?")

    commands = [
        ["bluetoothctl", "devices", "Paired"],
        ["bluetoothctl", "paired-devices"],
    ]

    for cmd in commands:
        try:
            out = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
            )

        except (subprocess.TimeoutExpired, FileNotFoundError):
            continue

        if out.returncode == 0 and out.stdout.strip():
            devices = []

            for line in out.stdout.splitlines():
                match = re.match(
                    r"Device\s+([0-9A-Fa-f:]{17})\s+(.*)",
                    line.strip(),
                )

                if match:
                    devices.append(
                        (
                            match.group(1),
                            match.group(2),
                        )
                    )

            if devices:
                return devices

    return []


def check_permissions() -> None:
    if not shutil.which("bluetoothctl"):
        sys.exit(
            "Can't find bluetoothctl. Install the 'bluez' package for your "
            "distro (e.g. `sudo apt install bluez`)."
        )

    try:
        out = subprocess.run(
            ["bluetoothctl", "show"],
            capture_output=True,
            text=True,
            timeout=5,
        )

    except subprocess.TimeoutExpired:
        sys.exit(
            "bluetoothctl isn't responding. "
            "Is the bluetooth service running?"
        )

    if "Powered: yes" not in out.stdout:
        sys.exit(
            "Bluetooth adapter is off or unavailable.\n"
            "Try: bluetoothctl power on\n"
            "If that fails with a permissions error, add yourself to the "
            "'bluetooth' group (sudo usermod -aG bluetooth $USER), log out "
            "and back in, and check that bluetoothd is running "
            "(systemctl status bluetooth)."
        )


# --------------------------------------------------------------------------
# Sound
# --------------------------------------------------------------------------

class Clicker:
    """Parking-sensor style clicks whose rate depends on RSSI."""

    def __init__(self):
        self._enabled = shutil.which("aplay") or shutil.which("paplay")

        self._player = (
            "aplay"
            if shutil.which("aplay")
            else "paplay"
        )

        self._click_path = None

        if self._enabled:
            self._click_path = self._make_click_wav()

    @staticmethod
    def _make_click_wav() -> str:
        import struct
        import tempfile
        import wave

        path = tempfile.mktemp(suffix=".wav")

        rate = 22050
        dur = 0.03
        n = int(rate * dur)

        with wave.open(path, "w") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)

            frames = bytearray()

            for i in range(n):
                env = math.exp(-i / (n * 0.25))

                val = int(
                    32767
                    * 0.6
                    * env
                    * math.sin(2 * math.pi * 1200 * i / rate)
                )

                frames += struct.pack("<h", val)

            w.writeframes(bytes(frames))

        return path

    def interval_for(
        self,
        rssi: float,
        age: float = 0.0,
    ) -> float:

        points = [
            (-90, 1.4),
            (-72, 1.0),
            (-60, 0.4),
            (-50, 0.08),
            (-40, 0.05),
        ]

        if rssi <= points[0][0]:
            base = points[0][1]

        elif rssi >= points[-1][0]:
            base = points[-1][1]

        else:
            base = 1.0

            for (x0, y0), (x1, y1) in zip(
                points,
                points[1:],
            ):
                if x0 <= rssi <= x1:
                    frac = (rssi - x0) / (x1 - x0)

                    base = math.exp(
                        math.log(y0)
                        + frac
                        * (
                            math.log(y1)
                            - math.log(y0)
                        )
                    )

                    break

        if age <= FADE_HOLD:
            return base

        stretch = (
            1
            + min(
                (age - FADE_HOLD) / FADE_SPAN,
                1.0,
            )
            * 9
        )

        return base * stretch

    def click(self) -> None:
        if not self._enabled or not self._click_path:
            sys.stdout.write("\a")
            sys.stdout.flush()
            return

        subprocess.Popen(
            [
                self._player,
                self._click_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


# --------------------------------------------------------------------------
# Survey mode
# --------------------------------------------------------------------------

async def survey(redact: Redactor) -> None:
    readings: dict[str, Reading] = {}

    def on_detect(
        device: "BLEDevice",
        adv: "AdvertisementData",
    ) -> None:

        # Try the name supplied by the advertisement first.
        name = adv.local_name

        # Bleak may also have a name from BlueZ.
        if not name:
            name = device.name

        r = readings.get(device.address)

        if r is None:
            r = Reading(
                address=device.address,
                name=name,
                rssi=adv.rssi,
                kind="Bluetooth device",
            )

            readings[device.address] = r

        else:
            r.rssi = adv.rssi
            r.last_update = time.monotonic()

            if name:
                r.name = name

        r.sample_count += 1

    scanner = BleakScanner(
        detection_callback=on_detect
    )

    await scanner.start()

    print(
        "Scanning for nearby Bluetooth devices. "
        "Ctrl-C to stop.\n"
    )

    try:
        while True:
            await asyncio.sleep(0.5)

            now = time.monotonic()

            # BlueZ can know a device's name even when the current BLE
            # advertisement doesn't contain one.
            names = bluez_device_names()

            for address, bluez_name in names.items():
                reading = readings.get(address)

                if reading and bluez_name:
                    reading.name = bluez_name

            rows = [
                r
                for r in readings.values()
                if now - r.last_update < 60
            ]

            rows.sort(
                key=lambda r: r.rssi,
                reverse=True,
            )

            sys.stdout.write(
                "\033[2J\033[H"
            )

            print(
                f"{'RSSI':>6}  "
                f"{'SIGNAL':<22} "
                f"{'ADDRESS':<19} "
                f"{'LAST PING':<12} "
                f"NAME"
            )

            for r in rows:
                age = now - r.last_update

                bar = dbm_bar(r.rssi)

                rssi_str = f"{r.rssi:d}"

                address = redact.address(
                    r.address
                )

                name = redact.name(
                    r.address,
                    r.name or "(no name)",
                    r.kind,
                )

                line = (
                    f"{rssi_str:>6}  "
                    f"{bar:<22} "
                    f"{address:<19} "
                    f"{age_str(age):<12} "
                    f"{name}"
                )

                print(
                    fade(line, age)
                )

            if not rows:
                print("  (nothing yet)")

    except asyncio.CancelledError:
        pass

    finally:
        await scanner.stop()


# --------------------------------------------------------------------------
# Hunt mode
# --------------------------------------------------------------------------

async def hunt(
    target: str,
    sound: bool,
    redact: Redactor,
) -> None:

    target_lower = target.lower()

    is_addr = bool(
        MAC_RE.fullmatch(target)
    )

    current = Reading(
        address="",
        name=None,
        rssi=-999,
        kind="Bluetooth device",
    )

    found_once = False

    clicker = (
        Clicker()
        if sound
        else None
    )

    click_task: asyncio.Task | None = None

    def matches(
        device: "BLEDevice",
        adv: "AdvertisementData",
    ) -> bool:

        if is_addr:
            return (
                device.address.lower()
                == target_lower
            )

        name = (
            adv.local_name
            or device.name
            or ""
        )

        return (
            target_lower
            in name.lower()
        )

    def on_detect(
        device: "BLEDevice",
        adv: "AdvertisementData",
    ) -> None:

        nonlocal found_once

        if not matches(device, adv):
            return

        current.address = device.address

        current.name = (
            adv.local_name
            or device.name
            or current.name
        )

        current.kind = "Bluetooth device"

        current.rssi = adv.rssi

        current.last_update = (
            time.monotonic()
        )

        current.sample_count += 1

        found_once = True

    async def click_loop():
        while True:
            now = time.monotonic()

            stale = (
                now - current.last_update
                > STALE_AFTER
            )

            if not stale and clicker:
                clicker.click()

                await asyncio.sleep(
                    clicker.interval_for(
                        current.rssi
                    )
                )

            else:
                await asyncio.sleep(0.1)

    scanner = BleakScanner(
        detection_callback=on_detect
    )

    await scanner.start()

    if clicker:
        click_task = asyncio.create_task(
            click_loop()
        )

    print(
        f"Hunting for '{target}'. "
        "Walk slowly and watch the bar. "
        "Ctrl-C to stop.\n"
    )

    try:
        while True:
            await asyncio.sleep(0.1)

            now = time.monotonic()

            age = (
                now - current.last_update
            )

            if current.address:
                names = bluez_device_names()

                bluez_name = names.get(
                    current.address.lower()
                )

                if bluez_name:
                    current.name = bluez_name

            sys.stdout.write(
                "\033[2J\033[H"
            )

            address_display = (
                redact.address(current.address)
                if current.address
                else "—"
            )

            name_display = (
                current.name
                or target
            )

            print(
                f"Target: {name_display} "
                f"({address_display})"
            )

            print()

            if not found_once:
                print("  not seen yet...")

            else:
                line = (
                    f"  {current.rssi:>4} dBm  "
                    f"{dbm_bar(current.rssi)}  "
                    f"{rough_meaning(current.rssi)}"
                )

                print(
                    fade(line, age)
                )

                print(
                    f"  last ping: "
                    f"{age_str(age)}"
                )

            print()

            print(
                " dBm      Rough meaning"
            )

            print(
                " -45 up   arm's reach"
            )

            print(
                " -60      same table"
            )

            print(
                " -72      same room"
            )

            print(
                " -85      far, or behind cover"
            )

            print(
                " below    very far, or shielded"
            )

    except asyncio.CancelledError:
        pass

    finally:
        if click_task:
            click_task.cancel()

        await scanner.stop()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        prog="findphone",
        description=(
            "Find nearby Bluetooth devices "
            "by signal strength."
        ),
    )

    parser.add_argument(
        "target",
        nargs="?",
        help=(
            "device name (or address) to hunt "
            "for; omit for survey mode"
        ),
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help=(
            "list paired devices and addresses"
        ),
    )

    parser.add_argument(
        "--sound",
        action="store_true",
        help=(
            "parking-sensor clicks in hunt "
            "mode (requires a target)"
        ),
    )

    parser.add_argument(
        "--redact",
        action="store_true",
        help=(
            "mask addresses / discovered names, "
            "for screen recording"
        ),
    )

    args = parser.parse_args()

    if args.sound and not args.target:
        parser.error(
            "--sound only applies in hunt mode "
            "(give a target name)"
        )

    check_permissions()

    redact = Redactor(
        args.redact
    )

    if args.list:
        devices = format_paired_devices()

        if not devices:
            print(
                "No paired devices found."
            )

            return

        print(
            f"{'ADDRESS':<19} NAME"
        )

        for address, name in devices:
            print(
                f"{address:<19} {name}"
            )

        return

    try:

        if args.target:
            asyncio.run(
                hunt(
                    args.target,
                    args.sound,
                    redact,
                )
            )

        else:
            asyncio.run(
                survey(redact)
            )

    except KeyboardInterrupt:
        print(
            "\nStopped."
        )


if __name__ == "__main__":
    main()
