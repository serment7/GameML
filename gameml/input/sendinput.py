"""Low-level ctypes SendInput wrapper for hardware-level input."""

import ctypes
import ctypes.wintypes as wt

user32 = ctypes.windll.user32

# Input type constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

# Mouse event flags
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

# Keyboard event flags
KEYEVENTF_KEYDOWN = 0x0000
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", INPUT_UNION),
    ]


def send_mouse_event(flags: int, dx: int, dy: int, data: int = 0):
    """Send a mouse input event via SendInput."""
    mi = MOUSEINPUT(
        dx=dx, dy=dy, mouseData=data, dwFlags=flags,
        time=0, dwExtraInfo=ctypes.pointer(ctypes.c_ulong(0))
    )
    inp = INPUT(type=INPUT_MOUSE)
    inp.union.mi = mi
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def send_key_event(vk: int, scan: int = 0, flags: int = 0):
    """Send a keyboard input event via SendInput.

    Uses scan codes for game compatibility. Most games use DirectInput/Raw Input
    which only responds to scan codes, not virtual key codes.
    """
    # Auto-resolve scan code from VK if not provided
    if scan == 0 and vk != 0:
        scan = user32.MapVirtualKeyW(vk, 0)  # MAPVK_VK_TO_VSC = 0

    # Check if this is an extended key (arrows, numpad enter, etc.)
    EXTENDED_KEYS = {
        0x21, 0x22, 0x23, 0x24,  # PageUp, PageDown, End, Home
        0x25, 0x26, 0x27, 0x28,  # Arrow keys
        0x2D, 0x2E,              # Insert, Delete
        0x5B, 0x5C,              # Win keys
        0x6F,                    # Numpad divide
        0x0D,                    # Enter (numpad variant)
    }
    if vk in EXTENDED_KEYS:
        flags |= KEYEVENTF_EXTENDEDKEY

    # Send as scan code so DirectInput/Raw Input games can receive it
    # wVk=0 forces scan code mode; games ignore virtual key codes
    ki = KEYBDINPUT(
        wVk=0, wScan=scan, dwFlags=flags | KEYEVENTF_SCANCODE,
        time=0, dwExtraInfo=ctypes.pointer(ctypes.c_ulong(0))
    )
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.union.ki = ki
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def send_mouse_move_absolute(x: int, y: int):
    """Move mouse to absolute screen position.
    Coordinates must be in 0-65535 normalized range.
    """
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)
    abs_x = int(x * 65535 / screen_w)
    abs_y = int(y * 65535 / screen_h)
    send_mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, abs_x, abs_y)


def send_click(x: int, y: int, button: str = "left"):
    """Click at absolute screen coordinates."""
    send_mouse_move_absolute(x, y)

    if button == "left":
        send_mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0)
        send_mouse_event(MOUSEEVENTF_LEFTUP, 0, 0)
    elif button == "right":
        send_mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0)
        send_mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0)
    elif button == "middle":
        send_mouse_event(MOUSEEVENTF_MIDDLEDOWN, 0, 0)
        send_mouse_event(MOUSEEVENTF_MIDDLEUP, 0, 0)
