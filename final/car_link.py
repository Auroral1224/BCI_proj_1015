"""
Car link with a watchdog: a drop-in replacement for core.CarController (same
send_command / stop / close / port / mock) that notices a lost Bluetooth link,
reconnects on its own, and confirms the final STOP.

The Arduino car keeps executing its last command until it gets another one, so a
link that dies mid-step leaves the car running. The car echoes every received
character (BT.println), which this class uses as a heartbeat:

  * idle (last command was STOP '0'): send '0' every heartbeat_s and read the echo;
    never during a step, so StepDriver's timing is untouched
  * a write error, or no echo for timeout_s after a STOP '0' (heartbeat or a step's end) -> LOST: callbacks run
    (the car programs disarm and clear queued commands), the screen shows a red banner
  * while lost, a background thread retries every reconnect_s: the last port, then
    the port of the paired Bluetooth device named car_name (MAC from the Windows PnP
    tree), then a handshake scan of the other ports. FTDI ports (the Cygnus EEG
    receiver) and incoming-only Bluetooth ports are never touched. On success: three
    STOPs, and the program stays DISARMED until the operator arms again
  * close(): STOP, then wait for its echo (retried up to confirm_s)
  * turning speed: after every connect and reconnect (after the STOPs, before the program may
    arm: usable stays False meanwhile) send SPEED_UP '7' x reset_up, then SPEED_DOWN '8' x
    speed_down, 0.1 s apart. Never while driving (only right after a connect, the car stopped).

A car that never echoed (handshake failed at start) can only be watched through write
errors; status() reports that so the screen can warn.

core/car_serial.py is the teammates' module and is not modified: only its port ranking
and handshake helpers are reused.
"""

import re
import subprocess
import threading
import time
from typing import Callable, List, Optional, Tuple

from core import CarController
from final.config import SPEED_DOWN_CMD, SPEED_UP_CMD

try:
    import serial
    import serial.tools.list_ports
except ImportError:            # pragma: no cover - pyserial is a requirement
    serial = None

MAC_RE = re.compile(r"DEV_([0-9A-F]{12})", re.I)
EXCLUDE_HINTS = ("ftdi", "vid:pid=0403", "vid_0403")   # Cygnus EEG receiver (FTDI USB serial)
INCOMING_MAC = "000000000000"                           # BTHENUM ports without a remote device


def _describe(p) -> str:
    return " | ".join(str(getattr(p, k, "") or "") for k in ("device", "description", "manufacturer", "hwid"))


def excluded(p) -> bool:
    """Ports never probed: FTDI (the EEG receiver) and incoming-only Bluetooth ports."""
    text = _describe(p).lower()
    return any(h in text for h in EXCLUDE_HINTS) or INCOMING_MAC in str(getattr(p, "hwid", "") or "")


def mac_of_name(name: str) -> Optional[str]:
    """MAC (12 hex digits) of the paired Bluetooth device `name` (or `name` itself if it is a MAC)."""
    if not name:
        return None
    raw = name.replace(":", "").replace("-", "").upper()
    if re.fullmatch(r"[0-9A-F]{12}", raw):
        return raw
    cmd = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-PnpDevice -Class Bluetooth "
           "-ErrorAction SilentlyContinue | ForEach-Object { $_.FriendlyName + '|' + $_.InstanceId }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, timeout=20,
                             encoding="utf-8", errors="replace").stdout
    except Exception:
        return None
    for line in out.splitlines():
        fn, _, iid = line.partition("|")
        m = MAC_RE.search(iid)
        if fn.strip().lower() == name.strip().lower() and m:
            return m.group(1).upper()
    return None


def port_of_mac(mac: Optional[str]) -> Optional[str]:
    """COM port whose hardware id carries `mac` (outgoing Bluetooth SPP port of that device)."""
    if not mac or serial is None:
        return None
    for p in serial.tools.list_ports.comports():
        if mac in str(getattr(p, "hwid", "") or "").upper() and not excluded(p):
            return p.device
    return None


def scan_ports() -> List[str]:
    """Handshake-scan candidates, most likely first (core's ranking), minus excluded ports."""
    if serial is None:
        return []
    return [p.device for p in CarController.get_auto_port_candidates() if not excluded(p)]


def speed_kwargs(prof: dict) -> dict:
    """CarLink keyword arguments for the profile's turning speed (profile "car" section)."""
    car = prof.get("car", {})
    return {"speed_down": int(car.get("turn_speed_down", 0) or 0),
            "reset_up": int(car.get("turn_speed_reset_up", 0) or 0)}


class CarLink:
    def __init__(self, port: Optional[str] = None, mock: bool = False, car_name: Optional[str] = None,
                 heartbeat_s: float = 0.5, timeout_s: float = 2.0, reconnect_s: float = 2.0,
                 baudrate: int = 9600, verbose: bool = True, speed_down: int = 0, reset_up: int = 0,
                 on_tx: Optional[Callable[[str], None]] = None, setup_gap_s: float = 0.1):
        self.mock = mock
        self.port = port
        self.car_name = car_name
        self.heartbeat_s, self.timeout_s, self.reconnect_s = heartbeat_s, timeout_s, reconnect_s
        self.baudrate = baudrate
        self.verbose = verbose
        self.ser = None
        self.io = threading.RLock()                  # every serial read / write
        self.connected = False
        self.ever_connected = False
        self.echo_seen = False                       # the car has answered at least once
        self.last_command: Optional[str] = None
        self.last_tx = self.last_rx = 0.0
        self.pending_since: Optional[float] = None   # oldest command still waiting for its echo
        self.lost_t: Optional[float] = None
        self.lost_reason = ""
        self.reconnected_t: Optional[float] = None
        self.events: List[Tuple[float, str, str]] = []   # (time, kind, detail) for logs
        self.on_lost: List[Callable[[str], None]] = []
        self.on_reconnect: List[Callable[[str], None]] = []
        self.tx_log: List[Tuple[float, str]] = []    # mock: every command written (tests)
        self.mock_fault: Optional[str] = None        # mock: None / "write" (exception) / "silent" (no echo)
        self.mock_down_until = 0.0
        self._mac = None
        self._reconnecting = False                   # link back, but the STOPs / speed setup not yet sent
        self._running = True
        self.speed_down, self.reset_up = max(0, int(speed_down)), max(0, int(reset_up))
        self.setup_gap_s = setup_gap_s
        self.on_tx: List[Callable[[str], None]] = [on_tx] if on_tx else []   # every command written
        self.speed_sent = {SPEED_UP_CMD: 0, SPEED_DOWN_CMD: 0}               # every '7' / '8' written (logs)
        self.setup_note = ""                         # e.g. "speed 7x5 8x3" after the last setup
        if mock:
            self.port, self.connected, self.ever_connected, self.echo_seen = "MOCK", True, True, True
            self._speed_setup()
        else:
            self._initial_connect()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------- logging
    def _say(self, msg: str, red: bool = False):
        if self.verbose:
            print(("\033[91m" + msg + "\033[0m") if red else msg, flush=True)

    def _event(self, kind: str, detail: str = ""):
        self.events.append((time.time(), kind, detail))

    # ------------------------------------------------------------- connect
    def _open(self, dev: str, need_echo: bool) -> bool:
        """Open `dev` and probe it with '0'. Keeps it if it echoes (or opens, when need_echo is False)."""
        try:
            ser = serial.Serial(dev, self.baudrate, timeout=0.6, write_timeout=0.6)
            time.sleep(0.15)                          # RFCOMM link settling (as core)
        except Exception as e:
            self._say(f"[CAR] cannot open {dev}: {e}")
            return False
        ok, resp = CarController._probe_handshake(ser)
        if not ok and need_echo:
            self._say(f"[CAR] {dev} opened but no echo")
            try:
                ser.close()
            except Exception:
                pass
            return False
        ser.timeout, ser.write_timeout = 0, 0.5       # non-blocking reads in the watchdog loop
        with self.io:
            self.ser, self.port = ser, dev
            self.connected = self.ever_connected = True
            self.pending_since = None
            self.last_rx = time.time() if ok else self.last_rx
            self.echo_seen = self.echo_seen or ok
        self._say(f"[CAR] connected {dev}" + (f" (echo {resp!r})" if ok else "  [NO ECHO: cannot detect a lost link]"))
        return True

    def _candidates(self) -> List[Tuple[str, str]]:
        """(port, how) in the order to try: last / given port, the named car's port, then a scan."""
        out = []
        if self.port and self.port != "MOCK":
            out.append((self.port, "port"))
        if self.car_name:
            if self._mac is None:
                self._mac = mac_of_name(self.car_name) or ""
            dev = port_of_mac(self._mac)
            if dev:
                out.append((dev, f"name {self.car_name}"))
        out += [(d, "scan") for d in scan_ports()]
        seen, uniq = set(), []
        for d, how in out:
            if d not in seen:
                seen.add(d)
                uniq.append((d, how))
        return uniq

    def _initial_connect(self):
        if serial is None:
            self.lost_reason = "pyserial missing"
            return
        for dev, how in self._candidates():
            self._say(f"[CAR] trying {dev} ({how}) ...")
            # a port given explicitly (or found by name) is used even without echo, as core does;
            # scanned ports must answer (a scan must not latch onto some other device)
            if self._open(dev, need_echo=(how == "scan")):
                self._event("connected", dev)
                self._speed_setup()
                return
        self.lost_reason = "car not found"
        self._say("[CAR] no car found - will keep trying (pair / power on the car)", red=True)

    def _speed_setup(self) -> bool:
        """Turning-speed commands after a connect (the car is stopped; the program cannot arm yet)."""
        if not (self.reset_up or self.speed_down):
            return True
        if self.last_command not in (None, "0"):     # never while driving (cannot happen right after a connect)
            self._say("[CAR] speed setup skipped: the car is not stopped", red=True)
            return False
        n = {SPEED_UP_CMD: 0, SPEED_DOWN_CMD: 0}
        for cmd, count in ((SPEED_UP_CMD, self.reset_up), (SPEED_DOWN_CMD, self.speed_down)):
            for _ in range(count):
                if not self._write(cmd):
                    break
                n[cmd] += 1
                time.sleep(self.setup_gap_s)
        self._write("0")
        self.last_command = "0"
        self.setup_note = f"speed {SPEED_UP_CMD}x{n[SPEED_UP_CMD]} {SPEED_DOWN_CMD}x{n[SPEED_DOWN_CMD]}"
        self._event("speed_setup", self.setup_note)
        self._say(f"[CAR] turning speed set: sent '{SPEED_UP_CMD}' x {n[SPEED_UP_CMD]}, "
                  f"'{SPEED_DOWN_CMD}' x {n[SPEED_DOWN_CMD]}")
        return n[SPEED_UP_CMD] == self.reset_up and n[SPEED_DOWN_CMD] == self.speed_down

    def _reconnect(self) -> bool:
        if self.mock:
            if time.time() < self.mock_down_until:
                return False
            with self.io:
                self.mock_fault, self.connected = None, True
            return True
        for dev, how in self._candidates():
            need = self.echo_seen or how == "scan"
            if self._open(dev, need_echo=need):
                return True
        return False

    # ------------------------------------------------------------- serial I/O
    def _write(self, cmd: str) -> bool:
        with self.io:
            if not self.connected:
                return False
            try:
                if self.mock:
                    if self.mock_fault == "write":
                        raise IOError("mock write failure")
                    self.tx_log.append((time.time(), cmd))
                else:
                    self.ser.write(cmd.encode("ascii"))
                    self.ser.flush()
            except Exception as e:
                err = e
            else:
                err = None
                now = time.time()
                self.last_tx = now
                # only STOP '0' arms the no-reply timer: its echo is what the handshake proved; '1'/'3'/'4'
                # are not required to echo (a step always ends with '0' within step_s, which is then timed)
                if cmd == "0" and self.pending_since is None:
                    self.pending_since = now
                if self.mock and self.mock_fault != "silent":
                    self.last_rx, self.pending_since = now, None
        if err is not None:
            self._lost(f"write error: {err}")
            return False
        if cmd in self.speed_sent:
            self.speed_sent[cmd] += 1
        for cb in self.on_tx:
            try:
                cb(cmd)
            except Exception:
                pass
        return True

    def _read(self):
        with self.io:
            if not self.connected or self.mock:
                return
            try:
                n = self.ser.in_waiting
                data = self.ser.read(n) if n else b""
            except Exception as e:
                data, err = b"", e
            else:
                err = None
            if data:
                self.last_rx, self.pending_since, self.echo_seen = time.time(), None, True
        if err is not None:
            self._lost(f"read error: {err}")

    def _lost(self, reason: str):
        with self.io:
            if not self.connected:
                return
            self.connected = False
            self.lost_t, self.lost_reason = time.time(), reason
            self.pending_since = None
            ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        self._event("lost", reason)
        self._say(f"[CAR] LINK LOST at {time.strftime('%H:%M:%S')}: {reason} - TURN THE CAR OFF if it is moving",
                  red=True)
        for cb in list(self.on_lost):
            try:
                cb(reason)
            except Exception:
                pass

    # ------------------------------------------------------------- watchdog
    def _loop(self):
        next_try = 0.0
        while self._running:
            now = time.time()
            if self.connected:
                self._read()
                idle = self.last_command in (None, "0")
                if idle and now - self.last_tx >= self.heartbeat_s:
                    self._write("0")
                if self.echo_seen and self.pending_since is not None and \
                        time.time() - self.pending_since > self.timeout_s:
                    self._lost(f"no reply for {self.timeout_s:g} s")
            elif self.ever_connected or not self.mock:
                if now >= next_try:
                    self._reconnecting = True
                    if self._reconnect():
                        for _ in range(3):
                            self._write("0")
                            time.sleep(0.05)
                        self.last_command = "0"
                        self._speed_setup()
                        self.reconnected_t = time.time()
                        self._event("reconnected", self.port or "")
                        self._say(f"[CAR] reconnected {self.port} - still DISARMED, arm again to drive")
                        for cb in list(self.on_reconnect):
                            try:
                                cb((self.port or "") + (f" ({self.setup_note})" if self.setup_note else ""))
                            except Exception:
                                pass
                    self._reconnecting = False
                    next_try = time.time() + self.reconnect_s
            time.sleep(0.05)

    @property
    def usable(self) -> bool:
        """Connected and not in the middle of a reconnect / speed setup: the programs may arm only then."""
        return self.connected and not self._reconnecting

    # ------------------------------------------------------------- CarController API
    def send_command(self, cmd: str, force: bool = False) -> bool:
        """Same contract as core.CarController.send_command (force: resend an identical command)."""
        if not force and cmd == self.last_command and self.connected:
            return True
        self.last_command = cmd
        return self._write(cmd)

    def stop(self) -> bool:
        return self.send_command("0", force=True)

    def close(self, confirm_s: float = 2.0) -> bool:
        """STOP and wait for its echo (retried every 0.3 s, up to confirm_s). True if confirmed."""
        self._running = False
        self._thread.join(timeout=1.0)
        self.last_command = "0"
        confirmed = False
        t_end = time.time() + confirm_s
        while time.time() < t_end and not confirmed:
            if not self.connected:
                break
            sent = time.time()
            self._write("0")
            while time.time() < min(t_end, sent + 0.3):
                self._read()
                if self.last_rx >= sent:
                    confirmed = True
                    break
                time.sleep(0.02)
        if self.mock:
            confirmed = self.connected and self.mock_fault is None
        with self.io:
            ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        self._event("closed", "stop confirmed" if confirmed else "STOP NOT CONFIRMED")
        if not confirmed:
            self._say("STOP 未確認：請關車子電源  (STOP NOT CONFIRMED - TURN THE CAR OFF)", red=True)
        return confirmed

    # ------------------------------------------------------------- display / mock
    def status(self) -> Tuple[str, str]:
        """(level, text) for the screen: level ok / info / warn / lost."""
        now = time.time()
        if not self.connected:
            if self.ever_connected:
                return "lost", "車子斷線！請關車子電源  (CAR LINK LOST - TURN THE CAR OFF)"
            return "lost", "找不到車子（配對、開電源）  (NO CAR CONNECTED)"
        if self.reconnected_t and now - self.reconnected_t < 6.0:
            return "info", f"已重新連線 {self.port}，按 SPACE 重新啟動  (RECONNECTED {self.port})"
        if not self.echo_seen:
            return "warn", f"車子沒有回應：無法偵測斷線  (NO ECHO FROM {self.port})"
        return "ok", f"car {self.port}"

    def mock_fail(self, kind: str = "write", down_s: float = 4.0):
        """Mock only: break the link ('write' = next write raises, 'silent' = no echo); reconnect after down_s."""
        if not self.mock:
            return
        with self.io:
            self.mock_fault = kind
            self.mock_down_until = time.time() + down_s
