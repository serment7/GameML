"""Emergency stop via global keyboard hook (Win32 API)."""

import ctypes
import ctypes.wintypes as wt
import threading
import logging
import time
import os
import signal
from typing import List, Optional

from gameml.ipc import SharedBus

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
HC_ACTION = 0

logger = logging.getLogger(__name__)


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", ctypes.c_ulong),
        ("scanCode", ctypes.c_ulong),
        ("flags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


HOOKPROC = ctypes.WINFUNCTYPE(
    ctypes.c_long, ctypes.c_int, ctypes.c_ulong, ctypes.POINTER(KBDLLHOOKSTRUCT)
)


class EmergencyStop:
    """Global hotkey listener that terminates all child processes on Ctrl+Alt+Q."""

    def __init__(self, shared_bus: SharedBus, child_pids: Optional[List[int]] = None):
        self.bus = shared_bus
        self.child_pids = child_pids or []
        self._hook = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._keys_held = set()

        # Emergency stop key: F11
        self._required_modifiers = set()  # No modifiers needed
        self._trigger_key = 0x7A  # VK_F11

    def start(self):
        """Start the emergency stop listener in a high-priority thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run_hook, daemon=True)
        self._thread.start()
        logger.info("Emergency stop listener started (F11)")

    def stop(self):
        """Stop the listener."""
        self._running = False
        if self._hook:
            user32.UnhookWindowsHookEx(self._hook)
            self._hook = None

    def add_pid(self, pid: int):
        """Register a child process PID for termination."""
        if pid not in self.child_pids:
            self.child_pids.append(pid)

    def remove_pid(self, pid: int):
        if pid in self.child_pids:
            self.child_pids.remove(pid)

    def _run_hook(self):
        """Install low-level keyboard hook and run message loop."""
        # Set thread priority to time-critical
        handle = kernel32.GetCurrentThread()
        kernel32.SetThreadPriority(handle, 15)  # THREAD_PRIORITY_TIME_CRITICAL

        @HOOKPROC
        def hook_proc(nCode, wParam, lParam):
            if nCode == HC_ACTION:
                vk = lParam.contents.vkCode

                if wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                    self._keys_held.add(vk)

                    # Check if hotkey combo is pressed
                    if (vk == self._trigger_key and
                            self._required_modifiers.issubset(self._keys_held)):
                        self._execute_emergency_stop()
                else:
                    self._keys_held.discard(vk)

            return user32.CallNextHookEx(self._hook, nCode, wParam, lParam)

        # Must keep a reference to prevent GC
        self._hook_proc_ref = hook_proc

        self._hook = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, hook_proc, kernel32.GetModuleHandleW(None), 0
        )

        if not self._hook:
            logger.warning("Failed to install keyboard hook, falling back to polling")
            self._run_polling_fallback()
            return

        logger.info("Keyboard hook installed successfully")

        # Message loop required for the hook to work
        # Use PeekMessageW (non-blocking) so we can check self._running
        msg = wt.MSG()
        PM_REMOVE = 0x0001
        while self._running:
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            time.sleep(0.01)  # Yield CPU

    def _run_polling_fallback(self):
        """Fallback: poll GetAsyncKeyState when hook installation fails."""
        logger.info("Emergency stop polling active (F11)")

        VK_F11 = 0x7A

        while self._running:
            if user32.GetAsyncKeyState(VK_F11) & 0x8000:
                self._execute_emergency_stop()
                # Debounce: wait until key is released
                while user32.GetAsyncKeyState(VK_F11) & 0x8000:
                    time.sleep(0.05)

            time.sleep(0.05)  # 50ms polling interval

    def _execute_emergency_stop(self):
        """Immediately terminate all child processes."""
        start = time.perf_counter()
        logger.critical("!!! EMERGENCY STOP ACTIVATED !!!")

        # Set the shared emergency flag
        self.bus.trigger_emergency()

        # Terminate child processes directly via kernel32
        for pid in self.child_pids:
            try:
                handle = kernel32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
                if handle:
                    kernel32.TerminateProcess(handle, 1)
                    kernel32.CloseHandle(handle)
                    logger.info(f"Terminated process PID={pid}")
            except Exception as e:
                logger.error(f"Failed to terminate PID={pid}: {e}")

        # Release any held mouse buttons and keys
        self._release_all_inputs()

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.critical(f"Emergency stop completed in {elapsed_ms:.1f}ms")

    def _release_all_inputs(self):
        """Send key-up and mouse-up events to release all held inputs."""
        from gameml.input.sendinput import send_mouse_event, send_key_event
        from gameml.constants import (
            MOUSEEVENTF_LEFTUP, MOUSEEVENTF_RIGHTUP,
            KEYEVENTF_KEYUP,
        )

        try:
            # Release mouse buttons
            send_mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0)
            send_mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0)

            # Release common modifier keys
            for vk in [0x10, 0x11, 0x12]:  # Shift, Ctrl, Alt
                send_key_event(vk, 0, KEYEVENTF_KEYUP)
        except Exception:
            pass


class Watchdog:
    """Secondary safety: monitors process heartbeats."""

    def __init__(self, shared_bus: SharedBus, timeout_sec: float = 5.0):
        self.bus = shared_bus
        self.timeout = timeout_sec
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _monitor(self):
        while self._running:
            time.sleep(1.0)

            # Stop monitoring if emergency triggered or stop requested
            if self.bus.emergency or self.bus.stop_event.is_set():
                continue

            now = time.time()

            for name in ["vision", "strategy"]:
                last = self.bus.get_heartbeat(name)
                if last > 0 and (now - last) > self.timeout:
                    logger.warning(f"Watchdog: {name} process heartbeat timeout "
                                   f"({now - last:.1f}s)")
