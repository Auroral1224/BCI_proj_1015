"""
Pygame helpers: full-screen window with vsync, flicker targets, cached text and
the simulated track view.

Flicker uses sampled-sinusoid luminance, lum = 0.5 * (1 + sin(2*pi*f*t)), with t
taken at each (vsync-locked) frame. This works for any frequency below half the
refresh rate, not only refresh/n. Close other apps and keep the laptop on AC
power during use: dropped frames blur the SSVEP.
"""

import math
import time
from typing import Dict, Optional, Tuple

import pygame

WHITE, GREY, BLACK = (235, 235, 235), (110, 110, 110), (0, 0, 0)
GREEN, RED, YELLOW, CYAN = (60, 200, 90), (220, 60, 60), (240, 200, 40), (60, 190, 230)

# Simulated track (px): straight up, right turn, then up again (matches the
# corner types in the spec). Rects are (x, y, w, h); the car starts at (0, 0).
SIM_TRACK = [(-80, -580, 160, 640), (-80, -580, 660, 160), (420, -1100, 160, 680)]
SIM_CHECKPOINTS = [(0, -500), (500, -500), (500, -1050)]


def open_window(windowed: bool, title: str) -> pygame.Surface:
    pygame.init()
    pygame.display.set_caption(title)
    if windowed:
        size, flags = (1280, 720), pygame.SCALED
    else:
        info = pygame.display.Info()
        size, flags = (info.current_w, info.current_h), pygame.FULLSCREEN | pygame.SCALED
    try:
        screen = pygame.display.set_mode(size, flags, vsync=1)
    except pygame.error:
        print("[WARN] vsync not available; flicker timing will be less precise.")
        screen = pygame.display.set_mode(size, flags)
    pygame.mouse.set_visible(windowed)
    keys_direct()
    try:                                    # bring the window to the front (started from VS Code it may open behind)
        pygame.Window.from_display_module().focus()
    except Exception:
        pass
    return screen


def keys_direct():
    """Stop SDL text input so a Chinese IME cannot swallow SPACE / letter keys. Never raises."""
    try:
        pygame.key.stop_text_input()
    except Exception:
        pass


_had_focus = True
_hint_text = None


def focus_hint(screen):
    """Call once per frame: while the window has no keyboard focus, show a banner
    'click this window'. Re-disables IME text input whenever focus comes back."""
    global _had_focus, _hint_text
    try:
        focused = pygame.key.get_focused()
    except Exception:
        return
    if focused and not _had_focus:
        keys_direct()
    _had_focus = focused
    if focused:
        return
    if _hint_text is None:
        _hint_text = Text(max(18, screen.get_height() // 30), mono=False, zh=True)
    r = _hint_text.draw(screen, "點一下此視窗（切英文輸入）  CLICK THIS WINDOW", (screen.get_width() // 2, 8),
                        BLACK, "midtop")
    pygame.draw.rect(screen, YELLOW, r.inflate(24, 10))
    _hint_text.draw(screen, "點一下此視窗（切英文輸入）  CLICK THIS WINDOW", (screen.get_width() // 2, 8),
                    BLACK, "midtop")


_banner_text = None
_big_text = None
_line_text = None
_next_beep = 0.0
_BANNER = {"lost": (RED, WHITE), "manual": (RED, WHITE), "noecho": (RED, WHITE), "warn": (YELLOW, BLACK),
           "info": (GREEN, BLACK)}
_LINE = {"ok": GREY, "warn": YELLOW, "lost": RED}


def link_banner(screen, link) -> None:
    """Car link state (final/car_link.CarLink.status / detail_line), drawn every frame:
    a banner near the top (red: link lost / no echo = cannot arm; yellow: no echo but allowed;
    green: just reconnected), a large red box when a manual reconnect in Windows is needed,
    a beep every 2 s while the link is down, and an always-on line in the top-right corner:
    seconds since the car last answered, reconnect rounds, last error."""
    global _banner_text, _big_text, _line_text, _next_beep
    w, h = screen.get_size()
    if _banner_text is None:
        _banner_text = Text(max(22, h // 22), mono=False, zh=True)
        _big_text = Text(max(30, h // 12), mono=False, zh=True)
        _line_text = Text(max(14, h // 46), mono=False, zh=True)
    level, msg = link.status()
    if hasattr(link, "detail_line"):
        lv, line = link.detail_line()
        _line_text.draw(screen, line, (w - 10, 10), _LINE.get(lv, GREY), "topright")
    if level in ("lost", "manual") and time.time() >= _next_beep:
        _next_beep = time.time() + 2.0
        beep(660.0, 0.3)
    if level not in _BANNER:
        return
    bg, fg = _BANNER[level]
    if level == "manual":                                   # big, centre of the screen
        lines = [msg.split("  (")[0], "手動連回後程式會自己接上（不用重開）", "MANUAL RECONNECT NEEDED"]
        y = int(h * 0.35)
        rects = []
        for s in lines:
            rects.append(_big_text.draw(screen, s, (w // 2, y), fg, "midtop"))
            y = rects[-1].bottom + 10
        box = rects[0].unionall(rects[1:]).inflate(60, 40)
        pygame.draw.rect(screen, bg, box)
        y = int(h * 0.35)
        for s in lines:
            y = _big_text.draw(screen, s, (w // 2, y), fg, "midtop").bottom + 10
        return
    pos = (w // 2, int(h * 0.08))
    r = _banner_text.draw(screen, msg, pos, fg, "midtop")
    pygame.draw.rect(screen, bg, r.inflate(40, 16))
    _banner_text.draw(screen, msg, pos, fg, "midtop")


def exit_screen(screen, lines, color=WHITE, hold_s: float = 0.0):
    """Full-screen message while the program shuts down (e.g. waiting for the STOP echo)."""
    try:
        t = Text(max(22, screen.get_height() // 22), mono=False, zh=True)
        screen.fill(BLACK)
        y = screen.get_height() // 3
        for s in lines:
            r = t.draw(screen, s, (screen.get_width() // 2, y), color, "midtop")
            y = r.bottom + 12
        pygame.display.flip()
        t_end = time.time() + hold_s
        while time.time() < t_end:
            pygame.event.pump()
            time.sleep(0.05)
    except Exception:
        pass


_beep_sound = None


def beep(freq: float = 880.0, dur_s: float = 0.25):
    """Short tone (cue for eyes-closed blocks). Silently does nothing without audio."""
    global _beep_sound
    try:
        if _beep_sound is None:
            import numpy as np
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=1)
            sr = pygame.mixer.get_init()[0]
            t = np.arange(int(sr * dur_s)) / sr
            wave = (0.4 * 32767 * np.sin(2 * np.pi * freq * t) * np.minimum(1, (dur_s - t) * 40)).astype(np.int16)
            ch = pygame.mixer.get_init()[2]
            _beep_sound = pygame.sndarray.make_sound(wave if ch == 1 else np.repeat(wave[:, None], ch, axis=1))
        _beep_sound.play()
    except Exception:
        pass


def car_layout(w: int, h: int) -> Tuple[Dict[str, pygame.Rect], int]:
    """Targets: forward top-centre, left / right at mid-height on the sides."""
    box = int(min(w, h) * 0.24)
    centres = {"forward": (w // 2, int(h * 0.20)),
               "left": (int(w * 0.13), int(h * 0.55)),
               "right": (int(w * 0.87), int(h * 0.55))}
    rects = {}
    for lb, (cx, cy) in centres.items():
        r = pygame.Rect(0, 0, box, box)
        r.center = (cx, cy)
        rects[lb] = r
    return rects, box


def luminance(freq: float, t: float) -> float:
    return 0.5 * (1.0 + math.sin(2.0 * math.pi * freq * t))


def draw_target(screen, rect: pygame.Rect, freq: float, t: float, flicker: bool = True):
    v = int(255 * luminance(freq, t)) if flicker else 0
    screen.fill((v, v, v), rect)
    pygame.draw.rect(screen, GREY, rect, 2)


class Text:
    """Caches rendered strings: re-rendering every frame causes dropped frames."""

    def __init__(self, size: int, mono: bool = True, zh: bool = False):
        name = "microsoftjhenghei,microsoftyahei,simhei,notosanscjktc" if zh else \
               ("consolas,couriernew" if mono else "segoeui,arial")
        self.font = pygame.font.SysFont(name, size)
        self.cache: Dict[Tuple[str, tuple], pygame.Surface] = {}

    def draw(self, screen, s: str, pos, color=WHITE, anchor: str = "topleft"):
        key = (s, color)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) > 400:
                self.cache.clear()
            surf = self.cache[key] = self.font.render(s, True, color)
        r = surf.get_rect(**{anchor: pos})
        screen.blit(surf, r)
        return r


def in_track(x: float, y: float) -> bool:
    return any(rx <= x <= rx + rw and ry <= y <= ry + rh for rx, ry, rw, rh in SIM_TRACK)


def draw_sim(screen, area: pygame.Rect, sim, action: Optional[str], text: Text):
    """Top-down view of SimCar, scaled to fit `area` and centred on the car."""
    scale = area.height / 900.0
    ox = area.centerx - sim.x * scale
    oy = area.centery - sim.y * scale

    def tr(x, y):
        return int(ox + x * scale), int(oy + y * scale)

    screen.set_clip(area)
    screen.fill((60, 25, 25), area)
    for rx, ry, rw, rh in SIM_TRACK:
        x0, y0 = tr(rx, ry)
        screen.fill((40, 90, 50), pygame.Rect(x0, y0, int(rw * scale) + 1, int(rh * scale) + 1))
    for i, (cx, cy) in enumerate(SIM_CHECKPOINTS, 1):
        pygame.draw.circle(screen, YELLOW, tr(cx, cy), max(3, int(10 * scale)))
    if len(sim.trail) > 1:
        pygame.draw.lines(screen, CYAN, False, [tr(x, y) for x, y in sim.trail], 1)
    r = math.radians(sim.heading)
    cx, cy = tr(sim.x, sim.y)
    tip = (cx + 14 * math.cos(r), cy + 14 * math.sin(r))
    lft = (cx + 9 * math.cos(r + 2.5), cy + 9 * math.sin(r + 2.5))
    rgt = (cx + 9 * math.cos(r - 2.5), cy + 9 * math.sin(r - 2.5))
    ok = in_track(sim.x, sim.y)
    pygame.draw.polygon(screen, WHITE if ok else RED, [tip, lft, rgt])
    screen.set_clip(None)
    pygame.draw.rect(screen, GREY, area, 1)
    tf = getattr(sim, "turn_factor", 1.0)
    text.draw(screen, "SIM CAR" + (f"  turn x{tf:.2f}" if tf < 0.999 else "") + ("" if ok else "  OUT OF BOUNDS"),
              (area.x + 6, area.y + 4), WHITE if ok else RED)
    if action:
        text.draw(screen, action.upper(), (area.right - 6, area.y + 4), GREEN, "topright")
