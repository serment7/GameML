"""Windows window management utilities using ctypes."""

import ctypes
import ctypes.wintypes as wt
from typing import Optional, Tuple, List

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
psapi = ctypes.windll.psapi

# Process access rights
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class WindowManager:
    """Locate and manage game windows."""

    @staticmethod
    def find_window(title: str) -> Optional[int]:
        """Find a window by its title. Returns HWND or None."""
        hwnd = user32.FindWindowW(None, title)
        return hwnd if hwnd else None

    @staticmethod
    def find_windows_containing(substring: str) -> List[Tuple[int, str]]:
        """Find all windows whose title contains the substring."""
        results = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def enum_callback(hwnd, lparam):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value
                if substring.lower() in title.lower():
                    results.append((hwnd, title))
            return True

        user32.EnumWindows(enum_callback, 0)
        return results

    @staticmethod
    def get_pid_from_hwnd(hwnd: int) -> int:
        """Get the process ID that owns a window."""
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value

    @staticmethod
    def get_process_name(pid: int) -> str:
        """Get the executable name for a process ID."""
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid
        )
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(260)
            psapi.GetModuleBaseNameW(handle, None, buf, 260)
            return buf.value
        finally:
            kernel32.CloseHandle(handle)

    @staticmethod
    def find_window_by_process(process_name: str) -> Optional[int]:
        """Find the main window of a process by its executable name.

        Args:
            process_name: e.g. 'notepad.exe', 'Minecraft.exe', 'game.exe'
                          Case-insensitive, '.exe' suffix optional.

        Returns:
            HWND of the best matching window, or None.
        """
        proc = process_name.lower()
        if not proc.endswith(".exe"):
            proc += ".exe"

        candidates = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def enum_callback(hwnd, lparam):
            if not user32.IsWindowVisible(hwnd):
                return True

            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

            exe_name = WindowManager.get_process_name(pid.value)
            if exe_name.lower() == proc:
                # Get window title
                length = user32.GetWindowTextLengthW(hwnd)
                title = ""
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value

                # Get window size to prioritize main windows
                rect = RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                area = (rect.right - rect.left) * (rect.bottom - rect.top)

                candidates.append((hwnd, title, area))

            return True

        user32.EnumWindows(enum_callback, 0)

        if not candidates:
            return None

        # Return the window with the largest area (most likely the main window)
        candidates.sort(key=lambda c: c[2], reverse=True)
        best_hwnd, best_title, _ = candidates[0]
        return best_hwnd

    @staticmethod
    def list_visible_processes() -> List[Tuple[str, str, int]]:
        """List all visible windows with their process names.

        Returns:
            List of (process_name, window_title, hwnd) tuples.
        """
        results = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def enum_callback(hwnd, lparam):
            if not user32.IsWindowVisible(hwnd):
                return True

            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True

            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            exe_name = WindowManager.get_process_name(pid.value)

            if exe_name and title:
                results.append((exe_name, title, hwnd))

            return True

        user32.EnumWindows(enum_callback, 0)
        return results

    @staticmethod
    def get_client_rect(hwnd: int) -> Tuple[int, int, int, int]:
        """Get the client area rect in screen coordinates.
        Returns (left, top, right, bottom) in absolute screen coords.
        """
        client_rect = RECT()
        user32.GetClientRect(hwnd, ctypes.byref(client_rect))

        # Convert client (0,0) to screen coordinates
        pt = POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))

        left = pt.x
        top = pt.y
        right = pt.x + client_rect.right
        bottom = pt.y + client_rect.bottom

        return (left, top, right, bottom)

    @staticmethod
    def get_client_size(hwnd: int) -> Tuple[int, int]:
        """Get the client area width and height."""
        rect = RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        return (rect.right, rect.bottom)

    @staticmethod
    def bring_to_front(hwnd: int):
        """Bring window to foreground."""
        user32.SetForegroundWindow(hwnd)

    @staticmethod
    def is_foreground(hwnd: int) -> bool:
        """Check if the window is currently in the foreground."""
        return user32.GetForegroundWindow() == hwnd

    @staticmethod
    def is_window_valid(hwnd: int) -> bool:
        """Check if a window handle is still valid."""
        return bool(user32.IsWindow(hwnd))
