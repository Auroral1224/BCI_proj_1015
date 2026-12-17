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
errors: usable stays False (the programs cannot arm) unless allow_no_echo (--allow-no-echo).

Reconnecting (12/15): after a lost link the port is closed and the first reopen waits
reopen_delay_s (1 s, Windows must let go of the old RFCOMM link); a port open may take up to
open_timeout_s (8 s) and the probe is tried 3 times. After bt_reset_after (3) failed rounds,
bt_reset "auto" turns the Windows Bluetooth radio off and on (WinRT Windows.Devices.Radios,
no admin rights needed; the Cygnus receiver is an FTDI USB serial port, not Bluetooth). If
the link is still down after that, status() asks for a manual reconnect in Windows' Bluetooth
settings; the rounds go on, so a manual reconnect is picked up without restarting.
Every event (connect / probe / lost / reopen_try / reopen_fail + error / reconnected /
bt_reset / speed_setup) and a status row every second go to log_path (CSV), if given.

Keeping the car from running away (12/15, PC side only: the firmware has no timeout of its own):
  * STOP resend: a STOP '0' whose echo has not come back is sent again every stop_retry_s
    (0.2 s) instead of waiting for the next heartbeat
  * quick detection (12/15): heartbeat_s 0.25 s (was 0.5), timeout_s 0.8 s (was 2 s) = 4 STOPs
    in a row without an echo. A healthy HC-05 echoes in well under 0.1 s; a false stall only
    disarms (the port stays open), so it is cheap. Tune with hybrid_car --link-timeout
  * stall, not close: no reply for timeout_s (0.8 s, or a write timeout) = STALLED. The program
    disarms at once (on_lost), but the port stays open and '0' keeps going out every
    stop_retry_s for up to hold_open_s (5 s). Short Bluetooth stalls clear by themselves, and
    the queued STOPs reach the car the moment they do. Closing the port, as before, threw those
    STOPs away and turned a short stall into a full reopen while the car kept driving. If the
    car answers again: the usual 3 STOPs + speed setup, still DISARMED (event "recovered").
    Only after hold_open_s, or a real port error, is the port closed and reopened as above
  * fresh link for every move: '1' / '3' / '4' are refused (can_move() False, event
    "move_refused") unless the car answered within fresh_s (0.6 s; the 0.25 s heartbeat keeps that
    true on a healthy link). A step is never started on a link that has already gone quiet
  * power saving: power_warnings() checks whether Windows may switch the Bluetooth adapter off
    to save power, and whether USB selective suspend is on (both drop the car's link); they
    are printed at start (event "power_warning"). final/bt_power_fix.ps1 turns both off.

core/car_serial.py is the teammates' module and is not modified: only its port ranking
and handshake helpers are reused.
"""

import csv
import ctypes
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from core import CarController
from final.config import FWD_SPEED_DOWN_CMD, SPEED_DOWN_CMD, SPEED_UP_CMD

try:
    import serial
    import serial.tools.list_ports
except ImportError:            # pragma: no cover - pyserial is a requirement
    serial = None

MAC_RE = re.compile(r"DEV_([0-9A-F]{12})", re.I)
EXCLUDE_HINTS = ("ftdi", "vid:pid=0403", "vid_0403")   # Cygnus EEG receiver (FTDI USB serial)
INCOMING_MAC = "000000000000"                           # BTHENUM ports without a remote device
MOVE_CMDS = ("1", "2", "3", "4")                        # forward / backward / left / right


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


# WinRT radio switch (PowerShell 5.1, normal user rights). Prints "<access> <state before> <state after>".
_RADIO_PS = r"""Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and
  $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function W($op, [Type]$t) { $k = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $k.Wait(-1) | Out-Null; $k.Result }
[Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime] | Out-Null
$acc = W ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus])
$bt = (W ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])) |
  Where-Object { $_.Kind -eq 'Bluetooth' } | Select-Object -First 1
if ($bt -eq $null) { Write-Output "$acc none none"; exit }
$before = $bt.State
$r = W ($bt.SetStateAsync('Off')) ([Windows.Devices.Radios.RadioAccessStatus])
Start-Sleep -Milliseconds OFF_MS
$r2 = W ($bt.SetStateAsync('On')) ([Windows.Devices.Radios.RadioAccessStatus])
$t0 = Get-Date
while ($bt.State -ne 'On' -and ((Get-Date) - $t0).TotalSeconds -lt 5) { Start-Sleep -Milliseconds 100 }
Write-Output "$acc/$r/$r2 $before $($bt.State)"
"""


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def bt_radio_cycle(off_s: float = 2.0, timeout_s: float = 25.0) -> Tuple[bool, str]:
    """Turn the Windows Bluetooth radio off, wait off_s, turn it on (WinRT; no admin needed).
    Returns (ok, detail). Never raises."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                            _RADIO_PS.replace("OFF_MS", str(int(off_s * 1000)))],
                           capture_output=True, timeout=timeout_s, encoding="utf-8", errors="replace")
    except Exception as e:
        return False, f"powershell failed: {e}"
    out = (r.stdout or "").strip().splitlines()
    line = out[-1] if out else ""
    err = (r.stderr or "").strip().splitlines()
    parts = line.split()
    ok = len(parts) == 3 and parts[0].startswith("Allowed") and parts[2] == "On"
    return ok, line or ("error: " + (err[-1] if err else f"exit {r.returncode}"))


_POWER_PS = r"""$pm = Get-CimInstance -Namespace root\wmi -ClassName MSPower_DeviceEnable -ErrorAction SilentlyContinue
Get-PnpDevice -Class Bluetooth -PresentOnly -ErrorAction SilentlyContinue |
  Where-Object { $_.InstanceId -match '^(USB|PCI)\\' } | ForEach-Object {
    $id = $_.InstanceId
    $e = $pm | Where-Object { $_.InstanceName -like ($id + '*') } | Select-Object -First 1
    if ($e -ne $null -and $e.Enable) { 'RADIO_PM|' + $_.FriendlyName }
  }
$q = powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226
'USBSS|' + (($q | Select-String -Pattern '0x[0-9a-fA-F]{8}' -AllMatches).Matches.Value -join ',')
"""


def power_warnings(timeout_s: float = 15.0) -> List[str]:
    """Windows power-saving settings that can drop the car's Bluetooth link (read only, never raises):
    'allow the computer to turn off this device' on the Bluetooth adapter, USB selective suspend."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _POWER_PS],
                           capture_output=True, timeout=timeout_s, encoding="utf-8", errors="replace")
    except Exception:
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        kind, _, val = line.strip().partition("|")
        if kind == "RADIO_PM":
            out.append(f"Windows may switch the Bluetooth adapter off to save power ({val})")
        elif kind == "USBSS":
            vals = [v for v in val.split(",") if v]
            if len(vals) >= 2 and any(int(v, 16) != 0 for v in vals[-2:]):
                out.append("USB selective suspend is on (" + ", ".join(
                    f"{side} {'on' if int(v, 16) else 'off'}" for side, v in zip(("plugged in", "battery"),
                                                                                 vals[-2:])) + ")")
    return out


def speed_kwargs(prof: dict) -> dict:
    """CarLink keyword arguments for the profile's speed setup (profile "car" section)."""
    car = prof.get("car", {})
    return {"speed_down": int(car.get("turn_speed_down", 0) or 0),
            "reset_up": int(car.get("turn_speed_reset_up", 0) or 0),
            "fwd_speed_down": int(car.get("forward_speed_down", 0) or 0)}


class CarLink:
    def __init__(self, port: Optional[str] = None, mock: bool = False, car_name: Optional[str] = None,
                 heartbeat_s: float = 0.25, timeout_s: float = 0.8, reconnect_s: float = 2.0,
                 baudrate: int = 9600, verbose: bool = True, speed_down: int = 0, reset_up: int = 0,
                 fwd_speed_down: int = 0, on_tx: Optional[Callable[[str], None]] = None, setup_gap_s: float = 0.1,
                 log_path: Optional[Path] = None, allow_no_echo: bool = False, bt_reset: str = "auto",
                 reopen_delay_s: float = 1.0, open_timeout_s: float = 8.0, probe_tries: int = 3,
                 bt_reset_after: int = 3, mock_echo: bool = True, stop_retry_s: float = 0.2,
                 hold_open_s: float = 5.0, fresh_s: float = 0.6, check_power: bool = True):
        self.mock = mock
        self.stop_retry_s, self.hold_open_s, self.fresh_s = stop_retry_s, hold_open_s, fresh_s
        self.stalled = False                         # no reply: disarmed, port kept open, STOPs resent
        self.stall_t: Optional[float] = None
        self.n_stalls = self.n_recovered = self.n_refused = 0
        self.power_issues: List[str] = []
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
        self.fwd_speed_down = max(0, int(fwd_speed_down))
        self.setup_gap_s = setup_gap_s
        self.on_tx: List[Callable[[str], None]] = [on_tx] if on_tx else []   # every command written
        self.speed_sent = {SPEED_UP_CMD: 0, SPEED_DOWN_CMD: 0, FWD_SPEED_DOWN_CMD: 0}  # speed cmds written (logs)
        self.setup_note = ""                         # e.g. "speed 7x5 8x3" after the last setup
        self.allow_no_echo = allow_no_echo
        self.bt_reset_mode = bt_reset                # "auto" | "off"
        self.reopen_delay_s, self.open_timeout_s, self.probe_tries = reopen_delay_s, open_timeout_s, probe_tries
        self.bt_reset_after = bt_reset_after
        self.attempts = 0                            # reconnect rounds since the link was lost
        self.failed_rounds = 0                       # consecutive failed rounds (reset by a bt_reset)
        self.bt_resets: List[Tuple[float, bool, str]] = []
        self.bt_reset_done = False                   # this outage
        self.manual_needed = False                   # bt_reset did not help: ask for a manual reconnect
        self.last_error = ""
        self.mock_bt_reset_ok = True                 # mock: the simulated bt_reset brings the link back
        self._log_lock = threading.Lock()
        self._log_f = None
        self._log = None
        if log_path is not None:
            try:
                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                self._log_f = open(log_path, "w", newline="", encoding="utf-8", buffering=1)
                self._log = csv.writer(self._log_f)
                self._log.writerow(["time", "clock", "event", "port", "since_reply_s", "detail"])
            except OSError as e:
                self._say(f"[CAR] cannot write the link log {log_path}: {e}", red=True)
        self.log_path = log_path
        self.mock_echo = mock_echo
        if mock:
            self.port, self.connected, self.ever_connected, self.echo_seen = "MOCK", True, True, mock_echo
            self.last_rx = time.time() if mock_echo else 0.0
            self._event("connect", "mock" + ("" if mock_echo else " (no echo)"))
            self._speed_setup()
        else:
            if check_power:
                threading.Thread(target=self._check_power, daemon=True).start()
            self._initial_connect()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _check_power(self):
        self.power_issues = power_warnings()
        for w in self.power_issues:
            self._event("power_warning", w)
            self._say(f"[CAR] WARNING: {w} - this can drop the car's link. "
                      "Fix (once, as administrator): final\\bt_power_fix.ps1", red=True)

    # ------------------------------------------------------------- logging
    def _say(self, msg: str, red: bool = False):
        if self.verbose:
            print(("\033[91m" + msg + "\033[0m") if red else msg, flush=True)

    def _event(self, kind: str, detail: str = ""):
        now = time.time()
        self.events.append((now, kind, detail))
        if self._log is not None:
            since = f"{now - self.last_rx:.2f}" if self.last_rx else ""
            with self._log_lock:
                try:
                    self._log.writerow([f"{now:.3f}", time.strftime("%H:%M:%S", time.localtime(now)), kind,
                                        self.port or "", since, detail])
                except Exception:
                    pass

    def since_reply(self) -> Optional[float]:
        """Seconds since the car last answered (None = never)."""
        return time.time() - self.last_rx if self.last_rx else None

    # ------------------------------------------------------------- connect
    def _open_port(self, dev: str):
        """serial.Serial(dev) in a helper thread, given up after open_timeout_s (a Bluetooth COM port
        blocks in open() while Windows builds the RFCOMM link). Returns (ser or None, error text)."""
        box = {}

        def work():
            try:
                box["ser"] = serial.Serial(dev, self.baudrate, timeout=0.6, write_timeout=0.6)
            except Exception as e:
                box["err"] = f"{type(e).__name__}: {e}"

        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(self.open_timeout_s)
        if th.is_alive():
            return None, f"open timed out after {self.open_timeout_s:g} s"
        return box.get("ser"), box.get("err", "")

    def _open(self, dev: str, need_echo: bool) -> bool:
        """Open `dev` and probe it with '0' (probe_tries times). Keeps it if it echoes (or opens, when
        need_echo is False)."""
        self._event("reopen_try" if self.ever_connected else "open_try", dev)
        t0 = time.time()
        ser, err = self._open_port(dev)
        if ser is None:
            self.last_error = f"{dev}: {err}"
            self._event("reopen_fail" if self.ever_connected else "open_fail", f"{dev}: {err}")
            self._say(f"[CAR] cannot open {dev}: {err}")
            return False
        time.sleep(0.15)                              # RFCOMM link settling (as core)
        ok, resp = False, b""
        for k in range(max(1, self.probe_tries)):
            try:
                ok, resp = CarController._probe_handshake(ser)
            except Exception as e:
                ok, resp = False, f"{type(e).__name__}: {e}".encode()
            if ok:
                break
        self._event("probe", f"{dev}: " + (f"echo {resp!r}" if ok else f"no echo after {k + 1} tries")
                    + f" ({time.time() - t0:.1f} s)")
        if not ok and need_echo:
            self.last_error = f"{dev}: opened, no echo"
            self._event("reopen_fail" if self.ever_connected else "open_fail", f"{dev}: opened but no echo")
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
                self._event("connect", f"{dev} ({how})" + ("" if self.echo_seen else " NO ECHO"))
                self._speed_setup()
                return
        self.lost_reason = "car not found"
        self._event("not_found", self.last_error)
        self._say("[CAR] no car found - will keep trying (pair / power on the car)", red=True)

    def _speed_setup(self) -> bool:
        """Speed-setup commands after a connect (the car is stopped; the program cannot arm yet)."""
        if not (self.reset_up or self.speed_down or self.fwd_speed_down):
            return True
        if self.last_command not in (None, "0"):     # never while driving (cannot happen right after a connect)
            self._say("[CAR] speed setup skipped: the car is not stopped", red=True)
            return False
        n = {SPEED_UP_CMD: 0, SPEED_DOWN_CMD: 0, FWD_SPEED_DOWN_CMD: 0}
        for cmd, count in ((SPEED_UP_CMD, self.reset_up), (SPEED_DOWN_CMD, self.speed_down),
                           (FWD_SPEED_DOWN_CMD, self.fwd_speed_down)):
            for _ in range(count):
                if not self._write(cmd):
                    break
                n[cmd] += 1
                time.sleep(self.setup_gap_s)
        self._write("0")
        self.last_command = "0"
        self.setup_note = (f"speed {SPEED_UP_CMD}x{n[SPEED_UP_CMD]} {SPEED_DOWN_CMD}x{n[SPEED_DOWN_CMD]}"
                           + (f" {FWD_SPEED_DOWN_CMD}x{n[FWD_SPEED_DOWN_CMD]}" if self.fwd_speed_down else ""))
        self._event("speed_setup", self.setup_note)
        self._say(f"[CAR] speed set: sent '{SPEED_UP_CMD}' x {n[SPEED_UP_CMD]}, "
                  f"'{SPEED_DOWN_CMD}' x {n[SPEED_DOWN_CMD]}, '{FWD_SPEED_DOWN_CMD}' x {n[FWD_SPEED_DOWN_CMD]}")
        return (n[SPEED_UP_CMD] == self.reset_up and n[SPEED_DOWN_CMD] == self.speed_down
                and n[FWD_SPEED_DOWN_CMD] == self.fwd_speed_down)

    def _reconnect(self) -> bool:
        """One round over the candidate ports."""
        if self.mock:
            self._event("reopen_try", "MOCK")
            if time.time() < self.mock_down_until:
                self.last_error = "mock: link still down"
                self._event("reopen_fail", self.last_error)
                return False
            with self.io:
                self.mock_fault, self.connected = None, True
                self.last_rx = time.time() if self.echo_seen else self.last_rx
            return True
        cands = self._candidates()
        if not cands:
            self.last_error = "no COM port (Bluetooth off / car not paired?)"
            self._event("reopen_fail", self.last_error)
        for dev, how in cands:
            need = self.echo_seen or how == "scan"
            if self._open(dev, need_echo=need):
                return True
        return False

    def _bt_reset(self) -> bool:
        """Windows Bluetooth radio off / on. Mock: simulated (mock_bt_reset_ok)."""
        t0 = time.time()
        if self.mock:
            ok, detail = self.mock_bt_reset_ok, "mock radio cycle"
            if ok:
                self.mock_down_until = 0.0
        else:
            self._say("[CAR] reconnect keeps failing: turning Windows Bluetooth off and on ...", red=True)
            ok, detail = bt_radio_cycle()
            if not ok:
                detail += "; device disable/enable (pnputil) needs admin rights" + ("" if is_admin() else
                                                                                   " - not admin, skipped")
            else:
                time.sleep(1.5)                       # let the SPP COM ports come back
            self._mac = None                          # look the car's port up again
        dt = time.time() - t0
        self.bt_resets.append((time.time(), ok, detail))
        self._event("bt_reset", f"{'ok' if ok else 'FAILED'} in {dt:.1f} s: {detail}")
        self._say(f"[CAR] bt_reset {'ok' if ok else 'FAILED'} ({dt:.1f} s): {detail}", red=not ok)
        return ok

    # ------------------------------------------------------------- serial I/O
    def _write(self, cmd: str) -> bool:
        soft = False                                  # write timeout: the link stalls, the port is fine
        with self.io:
            if not self.connected:
                return False
            try:
                if self.mock:
                    if self.mock_fault == "silent" and self.stalled and time.time() >= self.mock_down_until:
                        self.mock_fault = None        # mock: the stall clears by itself
                    if self.mock_fault == "write":
                        raise IOError("mock write failure")
                    if self.mock_fault == "timeout":
                        raise TimeoutError("mock write timeout")
                    self.tx_log.append((time.time(), cmd))
                else:
                    self.ser.write(cmd.encode("ascii"))
                    self.ser.flush()
            except Exception as e:
                err = e
                soft = isinstance(e, TimeoutError) or (serial is not None and
                                                       isinstance(e, serial.SerialTimeoutException))
                self.last_tx = time.time()            # a timed-out write still paces the retries
            else:
                err = None
                now = time.time()
                self.last_tx = now
                # only STOP '0' arms the no-reply timer: its echo is what the handshake proved; '1'/'3'/'4'
                # are not required to echo (a step always ends with '0' within step_s, which is then timed)
                if cmd == "0" and self.pending_since is None:
                    self.pending_since = now
                if self.mock and self.mock_fault != "silent" and self.mock_echo:
                    self.last_rx, self.pending_since = now, None
        if err is not None:
            if soft:
                self._stall(f"write timeout: {err}")
            else:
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

    def _stall(self, reason: str):
        """No reply: disarm now (on_lost), but keep the port open and keep sending STOP."""
        with self.io:
            if not self.connected or self.stalled:
                return
            self.stalled, self.stall_t = True, time.time()
            self.lost_t, self.lost_reason = self.stall_t, reason
            self.n_stalls += 1
            self.attempts = 0
            self.last_command = "0"
        self._event("lost", f"stalled: {reason} (port kept open, resending STOP)")
        self._say(f"[CAR] NO REPLY at {time.strftime('%H:%M:%S')}: {reason} - resending STOP; "
                  "TURN THE CAR OFF if it is moving", red=True)
        for cb in list(self.on_lost):
            try:
                cb(reason)
            except Exception:
                pass

    def _recover(self):
        """The car answered again during a stall: same as a reconnect, without reopening the port."""
        with self.io:
            if not self.stalled:
                return
            self.stalled = False
            self._reconnecting = True
            self.pending_since = None
        self.n_recovered += 1
        self._event("recovered", f"{self.port}: reply after {time.time() - (self.stall_t or time.time()):.1f} s "
                    "of silence, port not reopened")
        self._after_reconnect("recovered")

    def _after_reconnect(self, how: str):
        """Three STOPs, turning-speed setup, callbacks; the program stays DISARMED."""
        self.manual_needed = False
        for _ in range(3):
            self._write("0")
            time.sleep(0.05)
        self.last_command = "0"
        self._speed_setup()
        self.reconnected_t = time.time()
        self._event("reconnected", f"{self.port} ({how}) after {self.attempts} rounds, "
                    f"{self.reconnected_t - (self.lost_t or self.reconnected_t):.1f} s")
        self._say(f"[CAR] reconnected {self.port} - still DISARMED, arm again to drive")
        for cb in list(self.on_reconnect):
            try:
                cb((self.port or "") + (f" ({self.setup_note})" if self.setup_note else ""))
            except Exception:
                pass
        self._reconnecting = False

    def _lost(self, reason: str):
        with self.io:
            if not self.connected:
                return
            notified = self.stalled                   # on_lost already ran when the stall began
            self.stalled = False
            self.connected = False
            self.lost_t, self.lost_reason = time.time(), reason
            self.attempts = self.failed_rounds = 0
            self.bt_reset_done = self.manual_needed = False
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
        if notified:
            return
        for cb in list(self.on_lost):
            try:
                cb(reason)
            except Exception:
                pass

    # ------------------------------------------------------------- watchdog
    def _loop(self):
        next_try = 0.0
        next_status = 0.0
        while self._running:
            now = time.time()
            if now >= next_status:                    # one status row per second in the link log
                next_status = now + 1.0
                s = self.since_reply()
                self._event("status", ("STALLED" if self.stalled else "up" if self.connected else "DOWN") + f" last_cmd={self.last_command}"
                            + (f" attempts={self.attempts}" if not self.connected else "")
                            + ("" if s is None else f" since_reply={s:.1f}"))
            if self.connected and self.stalled:
                self._read()
                if self.stalled and self.last_rx > (self.stall_t or 0):
                    self._recover()
                elif self.stalled and now - (self.stall_t or now) > self.hold_open_s:
                    self._lost(f"no reply for {self.timeout_s + self.hold_open_s:g} s (STOP resent "
                               f"every {self.stop_retry_s:g} s), reopening the port")
                elif self.stalled and now - self.last_tx >= self.stop_retry_s:
                    self._write("0")
            elif self.connected:
                self._read()
                idle = self.last_command in (None, "0")
                waiting = self.pending_since is not None and self.echo_seen   # a STOP not yet echoed
                gap = self.stop_retry_s if waiting else self.heartbeat_s
                if idle and now - self.last_tx >= gap:
                    self._write("0")
                if self.echo_seen and self.pending_since is not None and \
                        time.time() - self.pending_since > self.timeout_s:
                    self._stall(f"no reply for {self.timeout_s:g} s")
            elif self.ever_connected or not self.mock:
                if self.lost_t is not None:           # Windows needs a moment to let go of the old link
                    next_try = max(next_try, self.lost_t + self.reopen_delay_s)
                if now >= next_try:
                    self._reconnecting = True
                    self.attempts += 1
                    ok = self._reconnect()
                    if not ok:
                        self.failed_rounds += 1
                        if self.failed_rounds >= self.bt_reset_after:
                            if self.bt_reset_mode == "auto" and not self.bt_reset_done:
                                self.bt_reset_done = True
                                self.failed_rounds = 0
                                if self._bt_reset():
                                    ok = self._reconnect()
                                    if not ok:
                                        self.failed_rounds += 1
                                else:                 # the reset itself failed: ask the person now
                                    self.failed_rounds = self.bt_reset_after
                            reset_used = self.bt_reset_done or self.bt_reset_mode != "auto"
                            if reset_used and self.failed_rounds >= self.bt_reset_after \
                                    and not self.manual_needed:
                                self.manual_needed = True
                                self._event("manual_needed", self.last_error)
                                self._say(f"[CAR] please reconnect {self.car_name or 'the car'} in Windows "
                                          "Bluetooth settings (the program keeps trying)", red=True)
                    if ok:
                        self._after_reconnect("reopened")
                    self._reconnecting = False
                    next_try = time.time() + self.reconnect_s
            time.sleep(0.05)

    @property
    def usable(self) -> bool:
        """Connected, not in the middle of a reconnect / speed setup, and the car has answered (or
        allow_no_echo): the programs may arm only then."""
        return self.connected and not self.stalled and not self._reconnecting and \
            (self.echo_seen or self.allow_no_echo)

    def can_move(self) -> bool:
        """A move may start: usable, and (if the car echoes) it answered within fresh_s."""
        if not self.usable:
            return False
        if not self.echo_seen:
            return True                               # allow_no_echo: nothing to judge by
        s = self.since_reply()
        return s is not None and s <= self.fresh_s

    # ------------------------------------------------------------- CarController API
    def send_command(self, cmd: str, force: bool = False) -> bool:
        """Same contract as core.CarController.send_command (force: resend an identical command).
        A move ('1' / '2' / '3' / '4') is refused (False, nothing sent) unless can_move()."""
        if cmd in MOVE_CMDS and not self.can_move():
            self.n_refused += 1
            s = self.since_reply()
            self._event("move_refused", f"'{cmd}': " + ("stalled" if self.stalled else
                        "not usable" if not self.usable else f"last reply {s:.2f} s ago"))
            return False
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
        with self._log_lock:
            if self._log_f is not None:
                try:
                    self._log_f.close()
                except Exception:
                    pass
                self._log, self._log_f = None, None
        return confirmed

    # ------------------------------------------------------------- display / mock
    def status(self) -> Tuple[str, str]:
        """(level, text) for the screen: level ok / info / warn / noecho / lost / manual."""
        now = time.time()
        if self.connected and self.stalled:
            return "lost", "車子沒有回應，正在重送停止！請關車子電源  (NO REPLY - RESENDING STOP, TURN THE CAR OFF)"
        if not self.connected:
            if self.manual_needed:
                return "manual", f"請到 Windows 藍牙設定重新連線 {self.car_name or '車子'}  (RECONNECT IN WINDOWS SETTINGS)"
            if self.ever_connected:
                return "lost", "車子斷線！請關車子電源  (CAR LINK LOST - TURN THE CAR OFF)"
            return "lost", "找不到車子（配對、開電源）  (NO CAR CONNECTED)"
        if self.reconnected_t and now - self.reconnected_t < 6.0:
            return "info", f"已重新連線 {self.port}，按 SPACE 重新啟動  (RECONNECTED {self.port})"
        if not self.echo_seen:
            if self.allow_no_echo:
                return "warn", f"車子沒有回應：無法偵測斷線  (NO ECHO FROM {self.port})"
            return "noecho", f"車子沒有回應：無法偵測斷線，不能啟動  (NO ECHO FROM {self.port} - CANNOT ARM)"
        return "ok", f"car {self.port}"

    def detail_line(self) -> Tuple[str, str]:
        """(level, text) for the always-on status line: last reply age, reconnect attempts, last error."""
        s = self.since_reply()
        age = "從未回應" if s is None else f"{s:4.1f} 秒前"
        if self.connected and self.stalled:
            left = self.hold_open_s - (time.time() - (self.stall_t or time.time()))
            return "lost", f"車子最後回應 {age}  重送停止中，{max(0.0, left):.0f} 秒後重開連線  ({self.port})"
        if not self.connected:
            extra = f"  重連第 {self.attempts} 輪" + (f"  錯誤：{self.last_error[:60]}" if self.last_error else "")
            if self.bt_resets:
                extra += f"  藍牙重設 {'成功' if self.bt_resets[-1][1] else '失敗'}"
            return "lost", f"車子最後回應 {age}{extra}"
        return ("warn" if s is None or s > self.fresh_s else "ok"), f"車子最後回應 {age}  ({self.port})"

    def mock_fail(self, kind: str = "write", down_s: float = 4.0):
        """Mock only: break the link ('write' = next write raises, 'timeout' = writes time out, 'silent' = no
        echo); the link comes back after down_s (a 'silent' stall shorter than hold_open_s without a reopen)."""
        if not self.mock:
            return
        with self.io:
            self.mock_fault = kind
            self.mock_down_until = time.time() + down_s
