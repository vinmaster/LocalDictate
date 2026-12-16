"""Windows text injection via SendInput and KEYEVENTF_UNICODE (zero clipboard)."""

from __future__ import annotations

import ctypes
import logging
import sys

from .base import BaseInjector, InjectionError, chunk_text_utf16

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"

_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_ULONG_PTR = ctypes.c_size_t

_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_MENU = 0x12
_VK_LWIN = 0x5B
_VK_RWIN = 0x5C
_VK_RETURN = 0x0D
_MODIFIER_VKS = (
    0xA0,  # VK_LSHIFT
    0xA1,  # VK_RSHIFT
    0xA2,  # VK_LCONTROL
    0xA3,  # VK_RCONTROL
    0xA4,  # VK_LMENU
    0xA5,  # VK_RMENU
    _VK_LWIN,
    _VK_RWIN,
)
_PHYSICAL_MODIFIER_VKS = (_VK_SHIFT, _VK_CONTROL, _VK_MENU, _VK_LWIN, _VK_RWIN)

# Maximum characters per SendInput batch. The configured chunk_size is clamped
# to this value so a batch can never approach the Windows input buffer limit.
_MAX_CHARS_PER_BATCH = 32


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_uint32), ("u", _INPUTUNION)]


def _unicode_event(scan_code: int, *, key_up: bool) -> _INPUT:
    flags = _KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if key_up else 0)
    event = _INPUT()
    event.type = _INPUT_KEYBOARD
    event.ki = _KEYBDINPUT(wVk=0, wScan=scan_code, dwFlags=flags, time=0, dwExtraInfo=0)
    return event


def _virtual_key_event(vk: int, *, key_up: bool) -> _INPUT:
    flags = _KEYEVENTF_KEYUP if key_up else 0
    event = _INPUT()
    event.type = _INPUT_KEYBOARD
    event.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
    return event


class Win32UnicodeInjector(BaseInjector):
    """Inject Unicode text directly into the foreground window's input queue."""

    backend_name = "win32_unicode"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if not _IS_WINDOWS:
            raise InjectionError("The win32_unicode backend is only available on Windows")
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:  # pragma: no cover - only on non-Windows Python builds
            raise InjectionError("ctypes.WinDLL is not available on this Python build")
        try:
            self._user32 = win_dll("user32", use_last_error=True)
        except OSError as exc:
            raise InjectionError(f"Could not load user32.dll: {exc}") from exc
        self._user32.SendInput.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        ]
        self._user32.SendInput.restype = ctypes.c_uint
        self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._user32.GetAsyncKeyState.restype = ctypes.c_short

    # -- SendInput plumbing -------------------------------------------------

    def _send_inputs(self, events: list[_INPUT]) -> None:
        if not events:
            return
        array_type = _INPUT * len(events)
        array = array_type(*events)
        sent = self._user32.SendInput(len(events), array, ctypes.sizeof(_INPUT))
        if sent != len(events):
            get_last_error = getattr(ctypes, "get_last_error", lambda: 0)
            error_code = get_last_error()
            hint = ""
            if error_code == 5:  # ERROR_ACCESS_DENIED, typically UIPI
                hint = (
                    " The foreground window may be elevated; run LocalDictate at the "
                    "same integrity level (Administrator)."
                )
            raise InjectionError(
                f"SendInput injected {sent} of {len(events)} keyboard events "
                f"(Windows error {error_code}).{hint}"
            )

    # -- BaseInjector hooks -------------------------------------------------

    def _inject_text(self, text: str) -> None:
        max_units = max(1, min(self.chunk_size, _MAX_CHARS_PER_BATCH))
        chunks = list(chunk_text_utf16(text, max_units))
        for index, chunk in enumerate(chunks):
            events: list[_INPUT] = []
            for char in chunk:
                units = self._utf16_units(char)
                if len(units) == 2:
                    # A surrogate pair is sent as two key-downs followed by two
                    # key-ups, so both halves reach the target before release.
                    high, low = units
                    events.append(_unicode_event(high, key_up=False))
                    events.append(_unicode_event(low, key_up=False))
                    events.append(_unicode_event(high, key_up=True))
                    events.append(_unicode_event(low, key_up=True))
                else:
                    unit = units[0]
                    events.append(_unicode_event(unit, key_up=False))
                    events.append(_unicode_event(unit, key_up=True))
            self._send_inputs(events)
            if index < len(chunks) - 1:
                self._pace()

    def _send_enter(self) -> None:
        self._send_inputs(
            [
                _virtual_key_event(_VK_RETURN, key_up=False),
                _virtual_key_event(_VK_RETURN, key_up=True),
            ]
        )

    def _physical_modifiers_pressed(self) -> bool:
        for vk in _PHYSICAL_MODIFIER_VKS:
            if self._user32.GetAsyncKeyState(vk) & 0x8000:
                return True
        return False

    def _release_modifiers(self) -> None:
        self._send_inputs([_virtual_key_event(vk, key_up=True) for vk in _MODIFIER_VKS])

    # -- Helpers ------------------------------------------------------------

    @staticmethod
    def _utf16_units(char: str) -> list[int]:
        encoded = char.encode("utf-16-le", errors="surrogatepass")
        return [
            int.from_bytes(encoded[offset : offset + 2], "little")
            for offset in range(0, len(encoded), 2)
        ]
