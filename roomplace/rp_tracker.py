"""Phone head tracker: HTTPS page + WebSocket on ONE port, no third-party deps.

The phone page streams DeviceOrientation angles (alpha, beta, gamma).  We build
the W3C device->earth rotation matrix R and compute D = R @ R0.T, the
earth-frame rotation since the 'recenter' pose.  Because
    R = Rhead * M   (M = unknown, fixed mounting of phone on head)
    D = Rhead * M * M^T * Rhead0^T = Rhead * Rhead0^T
the mounting cancels out, so the phone can be strapped on in any orientation.
Yaw is the rotation of D about the vertical axis (CCW positive = turn left).
"""
import asyncio
import base64
import hashlib
import ipaddress
import json
import os
import socket
import ssl
import struct
import subprocess
import threading
import time

import numpy as np

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# ----------------------------------------------------------------- rotation math
def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def device_matrix(alpha, beta, gamma):
    """W3C DeviceOrientation: R = Rz(alpha) Rx(beta) Ry(gamma), degrees in."""
    return _rz(np.deg2rad(alpha)) @ _rx(np.deg2rad(beta)) @ _ry(np.deg2rad(gamma))


def yaw_of(D):
    """Rotation of D about the vertical axis (twist), radians, CCW positive."""
    return float(np.arctan2(D[1, 0], D[0, 0]))


class HeadTracker:
    """Thread-safe head pose (yaw + pitch) state fed by the phone.

    Yaw alone needs no calibration.  For pitch we must know which way the head
    faces in the phone's frame: start_nod() measures it from one nod (the nod's
    rotation axis is the head's left-right axis) and stores it in DEVICE
    coordinates (Mh), so recentering later stays valid:
        Rh = Mh^T (R0^T R) Mh      yaw = atan2(Rh10, Rh00)   elevation = asin(Rh20)
    """

    CAL_THRESHOLD = np.deg2rad(25.0)

    def __init__(self, flip=False):
        self.lock = threading.Lock()
        self.sign = -1.0 if flip else 1.0
        self.psign = 1.0
        self.R = None
        self.R0 = None
        self.Mh = None            # columns: head forward, left, up in device coordinates
        self.raw_yaw = 0.0
        self.raw_pitch = 0.0      # gaze elevation, radians, up positive
        self.t_last = 0.0
        self.count = 0
        self.cal_start = None
        self.nod = None
        self.message = "waiting for phone"
        self.stop = threading.Event()

    # -- called by the server thread
    def update(self, alpha, beta, gamma):
        R = device_matrix(alpha, beta, gamma)
        with self.lock:
            self.R = R
            if self.R0 is None:
                self.R0 = R
            self._pose()
            self.t_last = time.monotonic()
            self.count += 1
            if self.cal_start is not None:
                d = (self.raw_yaw - self.cal_start + np.pi) % (2 * np.pi) - np.pi
                if abs(d) > self.CAL_THRESHOLD:
                    self.sign = 1.0 if d > 0 else -1.0
                    self.cal_start = None
                    self.message = ("calibrated: left turn = %s. Face forward and recenter."
                                    % ("normal" if self.sign > 0 else "inverted"))
            if self.nod is not None:
                self._nod_step(R)

    def _pose(self):
        A = self.R0.T @ self.R
        if self.Mh is None:
            self.raw_yaw = yaw_of(self.R @ self.R0.T)
            self.raw_pitch = 0.0
        else:
            Rh = self.Mh.T @ A @ self.Mh
            self.raw_yaw = float(np.arctan2(Rh[1, 0], Rh[0, 0]))
            self.raw_pitch = float(np.arcsin(np.clip(Rh[2, 0], -1, 1)))

    def _nod_step(self, R):
        n = self.nod
        D = R @ n["R"].T
        ang = float(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)))
        if ang > n["max"]:
            n["max"], n["D"] = ang, D
        if n["max"] > np.deg2rad(15) and ang < 0.4 * n["max"]:
            D = n["D"]
            a = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
            a /= max(np.linalg.norm(a), 1e-9)          # rotation axis in the world frame
            if abs(a[2]) > 0.6:
                self.message = "nod not detected (keep your head upright and nod down/up). Try again."
            else:
                left = np.array([a[0], a[1], 0.0])
                left /= np.linalg.norm(left)
                fwd = np.cross(left, [0.0, 0.0, 1.0])  # left x up = forward
                world = np.stack([fwd, left, [0.0, 0.0, 1.0]], 1)
                self.Mh = n["R"].T @ world             # head axes in device coordinates
                self.R0 = n["R"].copy()                # recentre at the start of the nod
                self._pose()
                self.message = "pitch calibrated (nod %.0f deg). Look up to test; 'Invert pitch' if reversed." % np.rad2deg(n["max"])
            self.nod = None

    def recenter(self):
        with self.lock:
            if self.R is not None:
                self.R0 = self.R.copy()
                self.raw_yaw = 0.0
                self.raw_pitch = 0.0
                self.message = "recentered"

    def toggle_flip(self):
        with self.lock:
            self.sign = -self.sign
            self.message = "direction %s" % ("inverted" if self.sign < 0 else "normal")

    def toggle_pitch_flip(self):
        with self.lock:
            self.psign = -self.psign
            self.message = "pitch %s" % ("inverted" if self.psign < 0 else "normal")

    def start_calibration(self):
        with self.lock:
            self.cal_start = self.raw_yaw
            self.message = "calibrating: turn your head LEFT about 45 degrees"

    def start_nod(self):
        with self.lock:
            if self.R is None:
                self.message = "start the sensors first"
                return
            self.nod = dict(R=self.R.copy(), max=0.0, D=None)
            self.message = "look straight ahead, then nod DOWN once and come back up"

    # -- called by the audio / UI side
    @property
    def pitch_calibrated(self):
        return self.Mh is not None

    def get(self):
        """(yaw_rad CCW=left positive, seconds since last sample or inf)."""
        with self.lock:
            age = time.monotonic() - self.t_last if self.count else float("inf")
            return self.sign * self.raw_yaw, age

    def get_pose(self):
        """(yaw_rad left-positive, pitch_rad up-positive, seconds since last sample)."""
        with self.lock:
            age = time.monotonic() - self.t_last if self.count else float("inf")
            return self.sign * self.raw_yaw, self.psign * self.raw_pitch, age

    def status(self):
        with self.lock:
            return dict(yaw=float(np.rad2deg(self.sign * self.raw_yaw)), flip=self.sign < 0,
                        pitch=float(np.rad2deg(self.psign * self.raw_pitch)),
                        pcal=self.Mh is not None, msg=self.message, n=self.count)


# ----------------------------------------------------------------- phone page
PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>roomplace tracker</title><style>
:root{color-scheme:dark}
body{margin:0;padding:16px;font:16px/1.4 -apple-system,system-ui,sans-serif;background:#111;color:#eee}
h1{font-size:18px;margin:0 0 8px}
button{display:block;width:100%;margin:10px 0;padding:18px;font-size:18px;border:0;border-radius:12px;background:#2a6df4;color:#fff}
button.sec{background:#333}
#yaw{font-size:56px;text-align:center;margin:12px 0;font-variant-numeric:tabular-nums}
#msg,#st{color:#aaa;text-align:center;min-height:1.4em}
#dial{display:block;margin:0 auto;width:160px;height:160px}
</style></head><body>
<h1>roomplace head tracker</h1>
<button id="start">1. Start sensors</button>
<svg id="dial" viewBox="-50 -50 100 100"><circle r="46" fill="none" stroke="#444" stroke-width="2"/>
<g id="needle"><line x1="0" y1="0" x2="0" y2="-40" stroke="#2a6df4" stroke-width="4" stroke-linecap="round"/></g></svg>
<div id="yaw">--</div><div id="pit" style="text-align:center;color:#8ab">pitch --</div><div id="msg"></div><div id="st"></div>
<button id="rc" class="sec">Recenter in 5 s (then look straight ahead)</button>
<button id="cal" class="sec">Calibrate direction (turn head left)</button>
<button id="flip" class="sec">Invert direction</button>
<button id="nod" class="sec">Calibrate pitch (look straight, nod DOWN once)</button>
<button id="pflip" class="sec">Invert pitch</button>
<script>
let ws=null,wake=null,got=0,started=false;
const $=id=>document.getElementById(id), msg=t=>$('msg').textContent=t;
function connect(){
  ws=new WebSocket('wss://'+location.host+'/ws');
  ws.onopen=()=>{$('st').textContent='connected'};
  ws.onclose=()=>{$('st').textContent='disconnected, retrying...';if(started)setTimeout(connect,1000)};
  ws.onmessage=e=>{const s=JSON.parse(e.data);
    $('yaw').textContent=s.yaw.toFixed(0)+'°';
    $('needle').setAttribute('transform','rotate('+(-s.yaw)+')');
    $('pit').textContent=s.pcal?('pitch '+s.pitch.toFixed(0)+'\u00b0 (up +)'):'pitch not calibrated (optional)';
    if(s.msg)msg(s.msg);};
}
function send(o){if(ws&&ws.readyState===1)ws.send(JSON.stringify(o));}
function onOri(e){
  if(e.alpha===null||e.beta===null||e.gamma===null)return;
  got++;send({t:'o',a:e.alpha,b:e.beta,g:e.gamma});
}
async function lock(){try{if('wakeLock' in navigator)wake=await navigator.wakeLock.request('screen');
  else msg('No wake lock: set Auto-Lock to Never or the tracker will stop.');}catch(e){}}
document.addEventListener('visibilitychange',()=>{if(started&&document.visibilityState==='visible')lock();});
$('start').onclick=async()=>{
  if(!window.isSecureContext){msg('Needs HTTPS: accept the certificate warning and reload.');return;}
  if(typeof DeviceOrientationEvent==='undefined'){msg('No orientation sensor in this browser.');return;}
  if(typeof DeviceOrientationEvent.requestPermission==='function'){
    try{const r=await DeviceOrientationEvent.requestPermission();
      if(r!=='granted'){msg('Permission denied. Safari: Settings > Safari > Motion & Orientation Access.');return;}
    }catch(e){msg('Permission error: '+e);return;}
  }
  window.addEventListener('deviceorientation',onOri);
  started=true;connect();lock();$('start').textContent='Running (keep this page open)';
  setTimeout(()=>{if(!got)msg('No sensor data. On iOS check Motion & Orientation Access; desktop browsers have no sensor.');},2500);
};
$('rc').onclick=()=>{let n=5;const iv=setInterval(()=>{
  if(n>0){msg('recentering in '+n+'...');n--;}else{clearInterval(iv);send({t:'recenter'});}},1000);};
$('cal').onclick=()=>send({t:'cal'});
$('flip').onclick=()=>send({t:'flip'});
$('nod').onclick=()=>{let n=3;const iv=setInterval(()=>{
  if(n>0){msg('look straight ahead... '+n);n--;}else{clearInterval(iv);send({t:'nod'});}},1000);};
$('pflip').onclick=()=>send({t:'pflip'});
</script></body></html>
"""


# ----------------------------------------------------------------- TLS helpers
def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(ip, cert=None, key=None):
    """Return (certfile, keyfile); generates a self-signed pair for `ip` if needed."""
    if cert and key:
        return cert, key
    d = os.path.join(os.path.expanduser("~"), ".cache", "roomplace")
    os.makedirs(d, exist_ok=True)
    tag = ip.replace(".", "_")
    cf, kf = os.path.join(d, "cert_%s.pem" % tag), os.path.join(d, "key_%s.pem" % tag)
    if os.path.exists(cf) and os.path.exists(kf):
        return cf, kf
    try:
        import datetime
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        k = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "roomplace")])
        now = datetime.datetime.now(datetime.timezone.utc)
        san = x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                           x509.IPAddress(ipaddress.ip_address(ip)),
                                           x509.IPAddress(ipaddress.ip_address("127.0.0.1"))])
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
             .not_valid_after(now + datetime.timedelta(days=365)).add_extension(san, critical=False)
             .sign(k, hashes.SHA256()))
        open(cf, "wb").write(c.public_bytes(serialization.Encoding.PEM))
        open(kf, "wb").write(k.private_bytes(serialization.Encoding.PEM,
                                             serialization.PrivateFormat.PKCS8,
                                             serialization.NoEncryption()))
    except ImportError:
        try:
            subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
                            "ec_paramgen_curve:prime256v1", "-nodes", "-days", "365",
                            "-subj", "/CN=roomplace", "-addext",
                            "subjectAltName=DNS:localhost,IP:%s,IP:127.0.0.1" % ip,
                            "-keyout", kf, "-out", cf], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            raise SystemExit("cannot create a certificate: pip install cryptography, install openssl, "
                             "or pass --cert/--key")
    os.chmod(kf, 0o600)
    return cf, kf


# ----------------------------------------------------------------- server
def _frame(payload: bytes, opcode=0x1):
    n = len(payload)
    if n < 126:
        h = struct.pack("!BB", 0x80 | opcode, n)
    elif n < 65536:
        h = struct.pack("!BBH", 0x80 | opcode, 126, n)
    else:
        h = struct.pack("!BBQ", 0x80 | opcode, 127, n)
    return h + payload


async def _read_frame(reader):
    b0, b1 = await reader.readexactly(2)
    opcode, masked, n = b0 & 0x0F, b1 & 0x80, b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", await reader.readexactly(2))[0]
    elif n == 127:
        n = struct.unpack("!Q", await reader.readexactly(8))[0]
    if n > 1 << 20:
        raise ValueError("frame too large")
    mask = await reader.readexactly(4) if masked else None
    data = await reader.readexactly(n) if n else b""
    if mask:
        data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
    return opcode, data


class TrackerServer:
    def __init__(self, tracker, host="0.0.0.0", port=8443, cert=None, key=None):
        self.tracker, self.host, self.port = tracker, host, port
        self.ip = lan_ip()
        self.cert, self.key = ensure_cert(self.ip, cert, key)
        self.loop = None
        self.ready = threading.Event()
        self.error = None

    @property
    def url(self):
        return "https://%s:%d/" % (self.ip, self.port)

    def start(self):
        th = threading.Thread(target=self._run, daemon=True)
        th.start()
        self.ready.wait(5)
        if self.error:
            raise SystemExit("tracker server failed: %s (port %d busy? try --tracker-port)" % (self.error, self.port))
        return self

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(self.cert, self.key)
        try:
            srv = self.loop.run_until_complete(
                asyncio.start_server(self._handle, self.host, self.port, ssl=ctx))
        except OSError as e:
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        self.loop.run_forever()

    async def _handle(self, reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = head.decode("latin1").split("\r\n")
            _, path, _ = lines[0].split(" ", 2)
            hd = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    hd[k.strip().lower()] = v.strip()
            if path.split("?")[0] == "/ws" and hd.get("upgrade", "").lower() == "websocket":
                acc = base64.b64encode(hashlib.sha1(hd["sec-websocket-key"].encode() + GUID).digest())
                writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                             b"Connection: Upgrade\r\nSec-WebSocket-Accept: " + acc + b"\r\n\r\n")
                await writer.drain()
                await self._ws(reader, writer)
            elif path.split("?")[0] in ("/", "/index.html"):
                body = PAGE.encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                             b"Cache-Control: no-store\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                             % len(body) + body)
                await writer.drain()
            else:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, ssl.SSLError,
                ValueError, KeyError, OSError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _ws(self, reader, writer):
        tr = self.tracker

        async def pusher():
            while True:
                writer.write(_frame(json.dumps(tr.status()).encode()))
                await writer.drain()
                await asyncio.sleep(0.1)

        task = asyncio.ensure_future(pusher())
        try:
            while True:
                op, data = await _read_frame(reader)
                if op == 0x8:
                    break
                if op == 0x9:
                    writer.write(_frame(data, 0xA))
                    continue
                if op != 0x1:
                    continue
                try:
                    m = json.loads(data)
                    t = m.get("t")
                    if t == "o":
                        tr.update(float(m["a"]), float(m["b"]), float(m["g"]))
                    elif t == "recenter":
                        tr.recenter()
                    elif t == "flip":
                        tr.toggle_flip()
                    elif t == "cal":
                        tr.start_calibration()
                    elif t == "nod":
                        tr.start_nod()
                    elif t == "pflip":
                        tr.toggle_pitch_flip()
                except (ValueError, KeyError, TypeError):
                    pass
        finally:
            task.cancel()


# ----------------------------------------------------------------- terminal keys
def key_listener(tracker, extra=None):
    """r = recenter, f = flip yaw, n = nod-calibrate pitch, p = flip pitch, q = quit.  Silently skipped without a TTY."""
    import sys
    if not sys.stdin or not sys.stdin.isatty():
        return

    def loop():
        try:
            if os.name == "nt":
                import msvcrt
                get = lambda: msvcrt.getwch() if msvcrt.kbhit() else None
                restore = lambda: None
            else:
                import select, termios, tty
                fd = sys.stdin.fileno()
                old = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                restore = lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)
                get = lambda: sys.stdin.read(1) if select.select([sys.stdin], [], [], 0.1)[0] else None
            try:
                while not tracker.stop.is_set():
                    ch = get()
                    if ch is None:
                        time.sleep(0.05)
                    elif ch in "rR":
                        tracker.recenter()
                    elif ch in "fF":
                        tracker.toggle_flip()
                    elif ch in "nN":
                        tracker.start_nod()
                    elif ch in "pP":
                        tracker.toggle_pitch_flip()
                    elif ch in "qQ\x03":
                        tracker.stop.set()
            finally:
                restore()
        except Exception:
            pass

    threading.Thread(target=loop, daemon=True).start()
