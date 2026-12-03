#!/usr/bin/env python3
"""
Minecraft Server Launcher
=========================
Scans your drives for Minecraft server folders and lists them in a grid with
the version, folder name and a "Start Server" button.

Requirements : Python 3.8+ (tkinter ships with the python.org installers)
Run          : python mc_server_launcher.py

How servers are detected
------------------------
A folder counts as a server if it contains `server.properties` (or `eula.txt`
next to a .jar). `level.dat` alone is NOT used as the marker, because
single-player worlds in .minecraft/saves have one too.

How the version is detected (first hit wins)
--------------------------------------------
1. version.json / META-INF/versions.list inside the server .jar
2. Paper's version_history.json
3. "Starting minecraft server version X" in logs/latest.log
4. Version.Name inside the world's level.dat (last version that ran it)
5. A version number in the .jar file name
"""
from __future__ import annotations

import gzip
import json
import os
import queue
import re
import shutil
import string
import struct
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".mc_server_launcher.json")
MAX_CONSOLE_LINES = 5000

# Folder names (case-insensitive) that are never searched. Edit to taste.
SKIP_NAMES = {
    "windows", "program files", "program files (x86)", "programdata",
    "$recycle.bin", "system volume information", "recovery", "winsxs",
    "appdata", "application data", "local settings", "documents and settings",
    "node_modules", ".git", ".svn", "__pycache__", "site-packages",
    ".cache", ".gradle", ".m2", ".npm", ".cargo", ".rustup", "steamapps",
}
if IS_MAC:
    SKIP_NAMES.add("library")

# Absolute folders that are skipped on Linux/macOS.
SKIP_ABS = {
    "/proc", "/sys", "/dev", "/run", "/snap", "/usr", "/bin", "/sbin",
    "/lib", "/lib32", "/lib64", "/boot", "/etc", "/System", "/private",
    "/cores", "/Applications",
}


# --------------------------------------------------------------------------- #
#  Detection helpers
# --------------------------------------------------------------------------- #
VERSION_RE = re.compile(r"(?<![\w.])(\d+\.\d+(?:\.\d+)?|\d{2}w\d{2}[a-z])(?!\w)")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


@dataclass
class ServerInfo:
    path: str
    name: str
    version: str
    software: str


def path_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def read_properties(path: str) -> dict:
    props = {}
    try:
        with open(os.path.join(path, "server.properties"), encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    props[k.strip()] = v.strip()
    except OSError:
        pass
    return props


class _NBT:
    """Tiny NBT reader (just enough to read level.dat)."""

    def __init__(self, data: bytes):
        self.d, self.i = data, 0

    def take(self, n):
        b = self.d[self.i:self.i + n]
        if len(b) != n:
            raise ValueError("truncated NBT")
        self.i += n
        return b

    def num(self, fmt):
        return struct.unpack(">" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.num("H")).decode("utf-8", "replace")

    def payload(self, t):
        if t == 1: return self.num("b")
        if t == 2: return self.num("h")
        if t == 3: return self.num("i")
        if t == 4: return self.num("q")
        if t == 5: return self.num("f")
        if t == 6: return self.num("d")
        if t == 7: return self.take(self.num("i"))
        if t == 8: return self.string()
        if t == 9:
            et, n = self.num("B"), self.num("i")
            return [self.payload(et) for _ in range(n)]
        if t == 10:
            out = {}
            while True:
                et = self.num("B")
                if et == 0:
                    return out
                name = self.string()
                out[name] = self.payload(et)
        if t == 11: return self.take(4 * self.num("i"))
        if t == 12: return self.take(8 * self.num("i"))
        raise ValueError(f"bad NBT tag {t}")

    def root(self):
        t = self.num("B")
        self.string()
        return self.payload(t)


def version_from_level_dat(path: str, level_name: str):
    try:
        with gzip.open(os.path.join(path, level_name, "level.dat"), "rb") as f:
            data = _NBT(f.read()).root()
        name = data["Data"]["Version"]["Name"]
        return name or None
    except (OSError, ValueError, KeyError, TypeError, EOFError, struct.error):
        return None


def version_from_jar(jar_path: str):
    try:
        with zipfile.ZipFile(jar_path) as z:
            names = set(z.namelist())
            if "version.json" in names:
                data = json.loads(z.read("version.json").decode("utf-8", "replace"))
                v = data.get("name") or data.get("id")
                if v:
                    return str(v)
            if "META-INF/versions.list" in names:
                text = z.read("META-INF/versions.list").decode("utf-8", "replace")
                for line in text.splitlines():
                    for part in line.split("\t")[1:]:
                        m = VERSION_RE.search(part)
                        if m:
                            return m.group(1)
    except (OSError, zipfile.BadZipFile, ValueError, KeyError):
        pass
    return None


def version_from_paper_history(path: str):
    try:
        with open(os.path.join(path, "version_history.json"), encoding="utf-8") as f:
            cur = str(json.load(f).get("currentVersion", ""))
        m = re.search(r"MC:\s*([^)\s]+)", cur)
        return m.group(1) if m else None
    except (OSError, ValueError, AttributeError):
        return None


def version_from_log(path: str):
    try:
        with open(os.path.join(path, "logs", "latest.log"), encoding="utf-8", errors="replace") as f:
            head = f.read(65536)
    except OSError:
        return None
    m = re.search(r"Starting minecraft server version (\S+)", head)
    return m.group(1) if m else None


def jar_score(path: str, name: str):
    low = name.lower()
    if "installer" in low:
        return (-1, 0)
    keywords = ("fabric-server-launch", "server", "paper", "purpur", "spigot",
                "folia", "neoforge", "forge", "minecraft")
    score = 0
    for i, kw in enumerate(keywords):
        if kw in low:
            score = len(keywords) - i
            break
    try:
        size = os.path.getsize(os.path.join(path, name))
    except OSError:
        size = 0
    return (score, size)


def sorted_jars(path: str, entries):
    jars = [f for f in entries if f.lower().endswith(".jar")]
    jars.sort(key=lambda f: jar_score(path, f), reverse=True)
    return jars


def detect_version(path: str, jars) -> str | None:
    for jar in jars[:3]:
        v = version_from_jar(os.path.join(path, jar))
        if v:
            return v
    v = version_from_paper_history(path) or version_from_log(path)
    if v:
        return v
    level = read_properties(path).get("level-name", "world") or "world"
    v = version_from_level_dat(path, level)
    if v:
        return v
    for jar in jars:
        m = VERSION_RE.search(jar)
        if m:
            return m.group(1)
    return None


def detect_software(path: str, jars) -> str:
    names = " ".join(j.lower() for j in jars)

    def has(*p):
        return os.path.exists(os.path.join(path, *p))

    if "folia" in names: return "Folia"
    if "purpur" in names or has("purpur.yml"): return "Purpur"
    if "paper" in names or has("paper.yml") or has("config", "paper-global.yml"): return "Paper"
    if "neoforge" in names or has("libraries", "net", "neoforged"): return "NeoForge"
    if "forge" in names or has("libraries", "net", "minecraftforge"): return "Forge"
    if "quilt" in names: return "Quilt"
    if "fabric" in names or has(".fabric"): return "Fabric"
    if "spigot" in names or has("spigot.yml"): return "Spigot"
    if has("bukkit.yml"): return "CraftBukkit"
    return "Vanilla"


def analyze(path: str) -> ServerInfo:
    path = os.path.normpath(path)
    try:
        entries = os.listdir(path)
    except OSError:
        entries = []
    jars = sorted_jars(path, entries)
    return ServerInfo(
        path=path,
        name=os.path.basename(path) or path,
        version=detect_version(path, jars) or "Unknown",
        software=detect_software(path, jars),
    )


def looks_like_server(filenames) -> bool:
    low = {f.lower() for f in filenames}
    if "server.properties" in low:
        return True
    return "eula.txt" in low and any(f.endswith(".jar") for f in low)


# --------------------------------------------------------------------------- #
#  Scanning
# --------------------------------------------------------------------------- #
def default_roots():
    roots = [os.path.expanduser("~")]
    if IS_WIN:
        roots += [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]
    else:
        roots.append("/")
    return roots


def scan_worker(roots, out: queue.Queue, stop: threading.Event):
    done_roots = set()
    last = 0.0
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            if stop.is_set():
                out.put(("done", True))
                return
            now = time.monotonic()
            if now - last > 0.1:
                out.put(("progress", dirpath))
                last = now
            if looks_like_server(filenames):
                out.put(("found", analyze(dirpath)))
                dirnames[:] = []
                continue
            keep = []
            for d in dirnames:
                full = os.path.join(dirpath, d)
                if d.lower() in SKIP_NAMES or full in SKIP_ABS or path_key(full) in done_roots:
                    continue
                keep.append(d)
            dirnames[:] = keep
        done_roots.add(path_key(root))
    out.put(("done", False))


# --------------------------------------------------------------------------- #
#  Launching
# --------------------------------------------------------------------------- #
class LaunchError(Exception):
    pass


def find_java():
    j = shutil.which("java")
    if j:
        return j
    home = os.environ.get("JAVA_HOME")
    if home:
        cand = os.path.join(home, "bin", "java.exe" if IS_WIN else "java")
        if os.path.isfile(cand):
            return cand
    return None


def build_launch_command(path: str, ram_gb: int):
    """Returns (command list, human description). Runs with cwd=path."""
    entries = {f.lower(): f for f in os.listdir(path)}
    scripts = (["start.bat", "run.bat", "startserver.bat", "launch.bat"] if IS_WIN
               else ["start.sh", "run.sh", "startserver.sh", "launch.sh"])
    for s in scripts:
        if s in entries:
            real = entries[s]
            cmd = ["cmd", "/c", real] if IS_WIN else [shutil.which("bash") or "sh", real]
            return cmd, f"using {real}"

    jars = sorted_jars(path, entries.values())
    jars = [j for j in jars if jar_score(path, j)[0] >= 0]
    if not jars:
        raise LaunchError("No server .jar or start script (start.bat / start.sh / run.bat) "
                          "was found in this folder.")
    java = find_java()
    if not java:
        raise LaunchError("Java wasn't found. Install a JDK/JRE (Minecraft 1.20.5+ needs Java 21) "
                          "and make sure `java` is on your PATH.")
    return [java, f"-Xmx{ram_gb}G", "-jar", jars[0], "nogui"], f"using {jars[0]}"


def kill_tree(proc: subprocess.Popen):
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.kill()
    except OSError:
        pass


class ServerSession:
    """A running (or finished) server process plus its console window."""

    def __init__(self, app: "App", info: ServerInfo):
        self.app, self.info = app, info
        self.proc: subprocess.Popen | None = None
        self.alive = False
        self.q: queue.Queue = queue.Queue()
        self.win: tk.Toplevel | None = None

    @property
    def running(self) -> bool:
        return self.alive

    # -- window ------------------------------------------------------------
    def _ensure_window(self):
        if self.win is not None and self.win.winfo_exists():
            return
        win = tk.Toplevel(self.app.root)
        win.title(f"{self.info.name} — Minecraft {self.info.version}")
        win.geometry("880x520")
        win.protocol("WM_DELETE_WINDOW", self._close_window)

        bar = ttk.Frame(win, padding=8)
        bar.pack(side="bottom", fill="x")
        self.entry = ttk.Entry(bar)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self.send)
        ttk.Button(bar, text="Send", command=self.send).pack(side="left", padx=(6, 0))
        self.stop_btn = ttk.Button(bar, text="Stop Server", command=self.stop)
        self.stop_btn.pack(side="left", padx=(6, 0))

        frame = ttk.Frame(win)
        frame.pack(fill="both", expand=True)
        self.text = tk.Text(frame, bg="#1e1e1e", fg="#d4d4d4", insertbackground="#d4d4d4",
                            font=tkfont.nametofont("TkFixedFont"), wrap="word",
                            state="disabled", borderwidth=0, padx=8, pady=6)
        sb = ttk.Scrollbar(frame, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.win = win

    def _close_window(self):
        # Closing the console hides it; the server keeps running.
        if self.win is not None:
            self.win.withdraw()

    def show(self):
        self._ensure_window()
        self.win.deiconify()
        self.win.lift()
        self.entry.focus_set()

    def _append(self, text: str):
        t = self.text
        at_bottom = t.yview()[1] >= 0.999
        t.configure(state="normal")
        t.insert("end", text)
        lines = int(t.index("end-1c").split(".")[0])
        if lines > MAX_CONSOLE_LINES:
            t.delete("1.0", f"{lines - MAX_CONSOLE_LINES}.0")
        t.configure(state="disabled")
        if at_bottom:
            t.see("end")

    # -- process -----------------------------------------------------------
    def start(self, cmd, how: str):
        self._ensure_window()
        kwargs = {}
        if IS_WIN:
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        self._append(f"\n=== Starting {self.info.name} ({how}) ===\n$ {' '.join(cmd)}\n")
        try:
            proc = subprocess.Popen(
                cmd, cwd=self.info.path, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                bufsize=1, **kwargs)
        except OSError as e:
            self._append(f"[failed to start: {e}]\n")
            self.show()
            return
        self.proc = proc
        self.alive = True
        self.q = queue.Queue()
        threading.Thread(target=self._pump, args=(proc, self.q), daemon=True).start()
        self.stop_btn.state(["!disabled"])
        self.show()
        self.app.render()
        self._poll()

    @staticmethod
    def _pump(proc, q):
        try:
            for line in proc.stdout:
                q.put(line)
        except (OSError, ValueError):
            pass
        proc.wait()
        q.put(None)

    def _poll(self):
        chunks, finished = [], False
        try:
            for _ in range(2000):
                item = self.q.get_nowait()
                if item is None:
                    finished = True
                    break
                chunks.append(ANSI_RE.sub("", item))
        except queue.Empty:
            pass
        if chunks:
            self._append("".join(chunks))
        if finished:
            self.alive = False
            self._append(f"\n[process exited with code {self.proc.returncode}]\n")
            self.stop_btn.state(["disabled"])
            self.app.render()
            return
        self.win.after(50, self._poll)

    def send_raw(self, line: str) -> bool:
        if not self.alive or self.proc is None:
            return False
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def send(self, _event=None):
        cmd = self.entry.get().strip()
        if not cmd:
            return
        self.entry.delete(0, "end")
        if self.send_raw(cmd):
            self._append(f"> {cmd}\n")
        else:
            self._append("[server is not running]\n")

    def stop(self):
        if not self.alive:
            return
        self._append("> stop\n")
        self.send_raw("stop")
        proc = self.proc
        # Safety net: hard-kill if it hasn't exited after 30 seconds.
        self.win.after(30000, lambda: kill_tree(proc) if proc.poll() is None else None)


# --------------------------------------------------------------------------- #
#  UI
# --------------------------------------------------------------------------- #
class ScrollFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.inner.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(seq, self._on_wheel, add="+")

    def _on_wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        if w is None or not (str(w) == str(self) or str(w).startswith(str(self) + ".")):
            return
        if self.inner.winfo_reqheight() <= self.canvas.winfo_height():
            return
        if getattr(e, "num", None) == 4:
            d = -1
        elif getattr(e, "num", None) == 5:
            d = 1
        else:
            d = -1 if e.delta > 0 else 1
        self.canvas.yview_scroll(d * 2, "units")


def shorten(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n // 3] + "…" + text[-(n - n // 3 - 1):]


def open_folder(path: str):
    try:
        if IS_WIN:
            os.startfile(path)  # type: ignore[attr-defined]
        elif IS_MAC:
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError as e:
        messagebox.showerror("Couldn't open folder", str(e))


class App:
    MUTED = "#6b7280"
    GREEN = "#15803d"

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Minecraft Server Launcher")
        root.geometry("1000x560")
        root.minsize(780, 340)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        style = ttk.Style()
        if sys.platform.startswith("linux") and "clam" in style.theme_names():
            style.theme_use("clam")
        family = tkfont.nametofont("TkDefaultFont").actual("family")
        self.f_title = tkfont.Font(family=family, size=16, weight="bold")
        self.f_bold = tkfont.Font(family=family, size=11, weight="bold")
        self.f_norm = tkfont.Font(family=family, size=11)
        self.f_small = tkfont.Font(family=family, size=9)
        self.f_head = tkfont.Font(family=family, size=9, weight="bold")

        self.servers: dict[str, ServerInfo] = {}
        self.sessions: dict[str, ServerSession] = {}
        self.scanning = False
        self.scan_q: queue.Queue | None = None
        self.scan_stop: threading.Event | None = None

        first_run = not os.path.exists(CONFIG_PATH)
        cfg = self._load_config()
        self.ram_var = tk.StringVar(value=str(cfg.get("ram", 2)))
        self.status_var = tk.StringVar()

        self._build_ui()
        for p in cfg.get("servers", []):
            if os.path.isdir(p):
                self._add(analyze(p))
        self.render()
        if first_run:
            root.after(300, self.scan_all)

    # -- config ------------------------------------------------------------
    def _load_config(self) -> dict:
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save_config(self):
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump({"servers": [s.path for s in self.servers.values()],
                           "ram": self.ram_gb()}, f, indent=2)
        except OSError:
            pass

    def ram_gb(self) -> int:
        try:
            return max(1, min(128, int(self.ram_var.get())))
        except ValueError:
            return 2

    # -- layout ------------------------------------------------------------
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=(14, 12, 14, 6))
        top.pack(fill="x")
        ttk.Label(top, text="Minecraft Servers", font=self.f_title).pack(side="left")
        self.scan_all_btn = ttk.Button(top, text="Scan All Drives", command=self.scan_all)
        self.scan_all_btn.pack(side="right")
        self.scan_dir_btn = ttk.Button(top, text="Scan Folder…", command=self.scan_folder)
        self.scan_dir_btn.pack(side="right", padx=(0, 8))
        ttk.Spinbox(top, from_=1, to=128, width=4, textvariable=self.ram_var).pack(side="right", padx=(0, 14))
        ttk.Label(top, text="RAM (GB):").pack(side="right", padx=(0, 4))

        bar = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        bar.pack(fill="x")
        ttk.Label(bar, textvariable=self.status_var, foreground=self.MUTED).pack(side="left")
        self.stop_scan_btn = ttk.Button(bar, text="Stop", width=6, command=self.stop_scan)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=110)

        ttk.Separator(self.root).pack(fill="x")
        self.scroll = ScrollFrame(self.root)
        self.scroll.pack(fill="both", expand=True)

    def render(self):
        inner = self.scroll.inner
        for w in inner.winfo_children():
            w.destroy()
        infos = sorted(self.servers.values(), key=lambda s: (s.name.lower(), s.path.lower()))
        if not self.scanning:
            n = len(infos)
            self.status_var.set(f"{n} server{'s' if n != 1 else ''} found" if n else "")

        inner.columnconfigure(0, weight=1)
        if not infos:
            msg = "Scanning…" if self.scanning else \
                "No servers yet. Click “Scan All Drives” or “Scan Folder…” to look for some."
            ttk.Label(inner, text=msg, foreground=self.MUTED, padding=30).grid(row=0, column=0, columnspan=5)
            return

        for c, h in enumerate(["DIRECTORY", "VERSION", "SOFTWARE", "STATUS", ""]):
            ttk.Label(inner, text=h, font=self.f_head, foreground=self.MUTED).grid(
                row=0, column=c, sticky="w", padx=(16 if c == 0 else 10, 10), pady=(10, 6))
        ttk.Separator(inner).grid(row=1, column=0, columnspan=5, sticky="ew")

        for i, s in enumerate(infos):
            r = 2 + 2 * i
            sess = self.sessions.get(path_key(s.path))
            running = bool(sess and sess.running)

            cell = ttk.Frame(inner)
            cell.grid(row=r, column=0, sticky="w", padx=(16, 10), pady=8)
            ttk.Label(cell, text=s.name, font=self.f_bold).pack(anchor="w")
            ttk.Label(cell, text=shorten(s.path, 70), font=self.f_small,
                      foreground=self.MUTED).pack(anchor="w")

            ttk.Label(inner, text=s.version, font=self.f_norm).grid(row=r, column=1, sticky="w", padx=10)
            ttk.Label(inner, text=s.software, font=self.f_norm).grid(row=r, column=2, sticky="w", padx=10)
            ttk.Label(inner, text="● Running" if running else "Stopped", font=self.f_norm,
                      foreground=self.GREEN if running else self.MUTED).grid(row=r, column=3, sticky="w", padx=10)

            btns = ttk.Frame(inner)
            btns.grid(row=r, column=4, sticky="e", padx=(10, 16))
            ttk.Button(btns, text="Show Console" if running else "Start Server", width=14,
                       command=lambda info=s: self.start_or_show(info)).pack(side="left")
            ttk.Button(btns, text="Folder", width=7,
                       command=lambda p=s.path: open_folder(p)).pack(side="left", padx=(6, 0))
            ttk.Separator(inner).grid(row=r + 1, column=0, columnspan=5, sticky="ew")

    # -- scanning ----------------------------------------------------------
    def _add(self, info: ServerInfo):
        self.servers[path_key(info.path)] = info

    def scan_all(self):
        self.start_scan(default_roots())

    def scan_folder(self):
        d = filedialog.askdirectory(title="Choose a folder to scan")
        if d:
            self.start_scan([d])

    def start_scan(self, roots):
        if self.scanning:
            return
        self.scanning = True
        self.scan_q, self.scan_stop = queue.Queue(), threading.Event()
        threading.Thread(target=scan_worker, args=(roots, self.scan_q, self.scan_stop),
                         daemon=True).start()
        for b in (self.scan_all_btn, self.scan_dir_btn):
            b.state(["disabled"])
        self.stop_scan_btn.pack(side="right")
        self.progress.pack(side="right", padx=(0, 8))
        self.progress.start(12)
        self.status_var.set("Scanning…")
        self.render()
        self._poll_scan()

    def stop_scan(self):
        if self.scan_stop:
            self.scan_stop.set()

    def _poll_scan(self):
        changed = finished = False
        cancelled = False
        try:
            while True:
                kind, val = self.scan_q.get_nowait()
                if kind == "found":
                    self._add(val)
                    changed = True
                elif kind == "progress":
                    self.status_var.set("Scanning: " + shorten(val, 90))
                elif kind == "done":
                    finished, cancelled = True, val
        except queue.Empty:
            pass
        if finished:
            self.scanning = False
            self.progress.stop()
            self.progress.pack_forget()
            self.stop_scan_btn.pack_forget()
            for b in (self.scan_all_btn, self.scan_dir_btn):
                b.state(["!disabled"])
            self._save_config()
            self.render()
            if cancelled:
                self.status_var.set(self.status_var.get() + " (scan stopped)")
            return
        if changed:
            self.render()
        self.root.after(100, self._poll_scan)

    # -- launching ---------------------------------------------------------
    def start_or_show(self, info: ServerInfo):
        key = path_key(info.path)
        sess = self.sessions.get(key)
        if sess and sess.running:
            sess.show()
            return
        if not os.path.isdir(info.path):
            messagebox.showerror("Folder missing", f"{info.path} no longer exists.")
            return
        try:
            cmd, how = build_launch_command(info.path, self.ram_gb())
        except LaunchError as e:
            messagebox.showerror("Can't start server", str(e))
            return
        if sess is None:
            sess = self.sessions[key] = ServerSession(self, info)
        sess.start(cmd, how)
        self._save_config()

    def on_close(self):
        running = [s for s in self.sessions.values() if s.running]
        if running:
            if not messagebox.askyesno(
                    "Servers still running",
                    f"{len(running)} server(s) are still running.\nStop them and quit?"):
                return
            self.status_var.set("Stopping servers…")
            self.root.update_idletasks()
            for s in running:
                s.send_raw("stop")
            deadline = time.time() + 30
            for s in running:
                try:
                    s.proc.wait(timeout=max(0.1, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    kill_tree(s.proc)
        self.stop_scan()
        self._save_config()
        self.root.destroy()


def main():
    if IS_WIN:
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
