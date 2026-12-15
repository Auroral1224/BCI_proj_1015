"""
Step control on top of core.CarController.

The Arduino car keeps doing the last command until it gets another one, so a
"step" = send the move command, wait step_s, send STOP. Missed or late EEG
decisions therefore never leave the car running off the track.

SimCar is a top-down simulation shown on screen in --mock-car mode, to practise
and to tune step sizes before lab time.
"""

import math
import threading
import time
from typing import Dict, Optional

from .config import CAR_CMD, SPEED_DOWN_CMD, SPEED_UP_CMD


class StepDriver:
    def __init__(self, car, step_s: Dict[str, float], settle_s: float = 0.3):
        self.car = car
        self.step_s = dict(step_s)
        self.settle_s = settle_s
        self.current: Optional[str] = None     # label being executed (None = stopped)
        self.last_done = 0.0                   # time.time() when the last step ended
        self.n_steps = 0
        self.n_refused = 0                     # steps not started: the car link was not fresh
        self.refused_t = 0.0
        self._busy = threading.Event()
        self._abort = threading.Event()

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def _link_ok(self) -> bool:
        can_move = getattr(self.car, "can_move", None)       # CarLink: car answered within fresh_s
        return can_move is None or bool(can_move())

    def _refuse(self):
        self.n_refused += 1
        self.refused_t = time.time()

    def execute(self, label: str) -> bool:
        if self.busy or label not in CAR_CMD:
            return False
        if not self._link_ok():                 # never start a step on a link that has gone quiet
            self._refuse()
            return False
        self._busy.set()
        self._abort.clear()
        threading.Thread(target=self._run, args=(label,), daemon=True).start()
        return True

    def _run(self, label: str):
        try:
            if self.car.send_command(CAR_CMD[label], force=True) is False:
                self.car.send_command("0", force=True)       # refused / write failed: make sure it is stopped
                self._refuse()
                return
            self.current = label
            self.n_steps += 1
            self._abort.wait(self.step_s.get(label, 0.4))
            self.car.send_command("0", force=True)
            self.current = None
            self.last_done = time.time()
            self._abort.wait(self.settle_s)
        finally:
            self.current = None
            self._busy.clear()

    def stop(self):
        self._abort.set()
        self.car.send_command("0", force=True)
        self.current = None


class SimCar:
    """Very rough kinematics: forward = straight line, left/right = turn in place.

    Turning-speed commands (command(), wired to CarLink.on_tx): each SPEED_DOWN '8' multiplies
    the turn rate by TURN_STEP, each SPEED_UP '7' divides by it, within [TURN_MIN, 1]. The real
    firmware's step and limits are unknown: this only shows the effect on screen.
    """

    TURN_STEP, TURN_MIN = 0.7, 0.1

    def __init__(self, speed_px_s: float = 140.0, turn_deg_s: float = 180.0):
        self.speed = speed_px_s
        self.turn = turn_deg_s
        self.turn_factor = 1.0
        self.reset()

    def command(self, cmd: str):
        if cmd == SPEED_DOWN_CMD:
            self.turn_factor = max(self.TURN_MIN, self.turn_factor * self.TURN_STEP)
        elif cmd == SPEED_UP_CMD:
            self.turn_factor = min(1.0, self.turn_factor / self.TURN_STEP)

    def reset(self, x: float = 0.0, y: float = 0.0, heading_deg: float = -90.0):
        self.x, self.y, self.heading = x, y, heading_deg    # -90 = up the screen
        self.trail = [(x, y)]

    def update(self, dt: float, action: Optional[str]):
        if action == "forward":
            r = math.radians(self.heading)
            self.x += self.speed * dt * math.cos(r)
            self.y += self.speed * dt * math.sin(r)
            if math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 4:
                self.trail.append((self.x, self.y))
        elif action == "left":
            self.heading -= self.turn * self.turn_factor * dt
        elif action == "right":
            self.heading += self.turn * self.turn_factor * dt
