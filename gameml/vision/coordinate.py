"""Coordinate transformation between game window and screen.

Supports real-time tracking of window move/resize events.
"""

import ctypes
import ctypes.wintypes as wt
import threading
import time
import logging
from typing import Tuple, Optional, Callable

from gameml.utils.window import WindowManager

logger = logging.getLogger(__name__)

user32 = ctypes.windll.user32

# Window event constants
EVENT_OBJECT_LOCATIONCHANGE = 0x800B
WINEVENT_OUTOFCONTEXT = 0x0000
WINEVENT_SKIPOWNPROCESS = 0x0002


class CoordinateMapper:
    """Maps coordinates between game client area and screen coordinates.

    Automatically tracks window move/resize via a WinEvent hook so that
    coordinate mapping stays correct even when the user drags or resizes
    the game window.
    """

    def __init__(self, hwnd: int, auto_track: bool = True):
        self.hwnd = hwnd
        self._lock = threading.Lock()
        self._tracker_thread: Optional[threading.Thread] = None
        self._tracking = False
        self._on_change_cb: Optional[Callable] = None

        self._update_rect()

        if auto_track:
            self.start_tracking()

    def _update_rect(self):
        """Refresh the client area rect from the OS."""
        left, top, right, bottom = WindowManager.get_client_rect(self.hwnd)
        with self._lock:
            self.client_left = left
            self.client_top = top
            self.client_right = right
            self.client_bottom = bottom
            self.client_width = right - left
            self.client_height = bottom - top

    def refresh(self):
        """Manually refresh coordinates."""
        self._update_rect()

    # --- Tracking via WinEvent hook ----------------------------------------

    def start_tracking(self):
        """Start a background thread that listens for window move/resize."""
        if self._tracking:
            return
        self._tracking = True
        self._tracker_thread = threading.Thread(
            target=self._tracker_loop, daemon=True
        )
        self._tracker_thread.start()
        logger.info("Window position/size tracking started")

    def stop_tracking(self):
        """Stop the tracking thread."""
        self._tracking = False
        if self._tracker_thread:
            self._tracker_thread.join(timeout=2)
            self._tracker_thread = None

    def on_change(self, callback: Callable):
        """Register a callback invoked when the window moves or resizes."""
        self._on_change_cb = callback

    def _tracker_loop(self):
        """Install a WinEvent hook for LOCATIONCHANGE on the target window."""
        target_pid = ctypes.c_ulong(0)
        target_tid = user32.GetWindowThreadProcessId(
            self.hwnd, ctypes.byref(target_pid)
        )

        @ctypes.WINFUNCTYPE(
            None,
            ctypes.c_void_p,  # hWinEventHook
            ctypes.c_uint,    # event
            ctypes.c_void_p,  # hwnd
            ctypes.c_long,    # idObject
            ctypes.c_long,    # idChild
            ctypes.c_uint,    # idEventThread
            ctypes.c_uint,    # dwmsEventTime
        )
        def win_event_proc(hWinEventHook, event, hwnd, idObject,
                           idChild, idEventThread, dwmsEventTime):
            if hwnd == self.hwnd and idObject == 0:
                old_left = self.client_left
                old_top = self.client_top
                old_w = self.client_width
                old_h = self.client_height

                self._update_rect()

                moved = (old_left != self.client_left or
                         old_top != self.client_top)
                resized = (old_w != self.client_width or
                           old_h != self.client_height)

                if moved or resized:
                    action = []
                    if moved:
                        action.append("moved")
                    if resized:
                        action.append("resized")
                    logger.debug(
                        f"Window {'/'.join(action)}: "
                        f"pos=({self.client_left},{self.client_top}) "
                        f"size={self.client_width}x{self.client_height}"
                    )
                    if self._on_change_cb:
                        try:
                            self._on_change_cb(self)
                        except Exception:
                            pass

        # Must keep a reference to prevent GC
        self._win_event_proc_ref = win_event_proc

        hook = user32.SetWinEventHook(
            EVENT_OBJECT_LOCATIONCHANGE,
            EVENT_OBJECT_LOCATIONCHANGE,
            0,
            win_event_proc,
            target_pid.value,
            target_tid,
            WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
        )

        if not hook:
            # Fallback: poll-based tracking
            logger.warning("WinEvent hook failed, falling back to polling")
            self._poll_loop()
            return

        logger.debug(f"WinEvent hook installed for PID={target_pid.value}")

        # Message loop to keep the hook alive
        msg = wt.MSG()
        while self._tracking:
            result = user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0x0001)
            if result:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            else:
                time.sleep(0.01)

            # Check if window is still valid
            if not WindowManager.is_window_valid(self.hwnd):
                logger.warning("Game window closed")
                break

        user32.UnhookWinEvent(hook)

    def _poll_loop(self):
        """Fallback: poll window rect every 200ms."""
        while self._tracking:
            if not WindowManager.is_window_valid(self.hwnd):
                logger.warning("Game window closed")
                break

            old_left = self.client_left
            old_top = self.client_top
            old_w = self.client_width
            old_h = self.client_height

            self._update_rect()

            if (old_left != self.client_left or old_top != self.client_top or
                    old_w != self.client_width or old_h != self.client_height):
                logger.debug(
                    f"Window changed: pos=({self.client_left},{self.client_top}) "
                    f"size={self.client_width}x{self.client_height}"
                )
                if self._on_change_cb:
                    try:
                        self._on_change_cb(self)
                    except Exception:
                        pass

            time.sleep(0.2)

    # --- Coordinate conversion (thread-safe) --------------------------------

    def game_to_screen(self, gx: int, gy: int) -> Tuple[int, int]:
        """Convert game-relative coordinates to absolute screen coordinates."""
        with self._lock:
            return (self.client_left + gx, self.client_top + gy)

    def screen_to_game(self, sx: int, sy: int) -> Tuple[int, int]:
        """Convert absolute screen coordinates to game-relative coordinates."""
        with self._lock:
            return (sx - self.client_left, sy - self.client_top)

    def clamp(self, gx: int, gy: int, margin: int = 2) -> Tuple[int, int]:
        """Clamp game coordinates to stay within the client area."""
        with self._lock:
            gx = max(margin, min(self.client_width - margin, gx))
            gy = max(margin, min(self.client_height - margin, gy))
        return (gx, gy)

    def is_inside(self, sx: int, sy: int) -> bool:
        """Check if screen coordinates are inside the game client area."""
        with self._lock:
            return (self.client_left <= sx <= self.client_right and
                    self.client_top <= sy <= self.client_bottom)

    def normalize(self, gx: int, gy: int) -> Tuple[float, float]:
        """Normalize game coordinates to [0, 1] range."""
        with self._lock:
            nx = gx / max(self.client_width, 1)
            ny = gy / max(self.client_height, 1)
        return (nx, ny)

    def denormalize(self, nx: float, ny: float) -> Tuple[int, int]:
        """Convert normalized [0, 1] coordinates back to game pixels."""
        with self._lock:
            gx = int(nx * self.client_width)
            gy = int(ny * self.client_height)
        return (gx, gy)

    @property
    def capture_region(self) -> Tuple[int, int, int, int]:
        """Return the region tuple for dxcam capture (left, top, right, bottom)."""
        with self._lock:
            return (self.client_left, self.client_top,
                    self.client_right, self.client_bottom)

    @property
    def size(self) -> Tuple[int, int]:
        """Current client area size (width, height)."""
        with self._lock:
            return (self.client_width, self.client_height)

    @property
    def position(self) -> Tuple[int, int]:
        """Current client area top-left in screen coordinates."""
        with self._lock:
            return (self.client_left, self.client_top)
