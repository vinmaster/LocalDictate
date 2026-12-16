"""Linux text injection backends: X11 pynput/XTest, Wayland wtype, and ydotool."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import shutil
import subprocess
import sys
import time
from typing import Any

from .base import BaseInjector, InjectionError

logger = logging.getLogger(__name__)

# X11 keysyms for modifier keys (left/right, plus ISO_Level3_Shift/AltGr).
_X11_MODIFIER_KEYSYMS = (
    0xFFE1,  # XK_Shift_L
    0xFFE2,  # XK_Shift_R
    0xFFE3,  # XK_Control_L
    0xFFE4,  # XK_Control_R
    0xFFE7,  # XK_Meta_L
    0xFFE8,  # XK_Meta_R
    0xFFE9,  # XK_Alt_L
    0xFFEA,  # XK_Alt_R
    0xFFEB,  # XK_Super_L
    0xFFEC,  # XK_Super_R
    0xFFED,  # XK_Hyper_L
    0xFFEE,  # XK_Hyper_R
    0xFE03,  # XK_ISO_Level3_Shift (AltGr)
)

# Linux evdev key codes for modifiers (used by ydotool).
_YDOTOOL_MODIFIER_RELEASES = (29, 97, 42, 54, 56, 100, 125, 126)
_YDOTOOL_ENTER_PRESS_RELEASE = ("28:1", "28:0")

_WTYPE_MODIFIER_RELEASES = ("ctrl", "shift", "alt", "logo")

_X11_LIBRARY: Any = None


class PynputInjector(BaseInjector):
    """Cross-platform pynput controller; the default X11 backend.

    On X11, pynput uses XTest with dynamic keymap remapping for non-ASCII
    Unicode characters. No clipboard API is used.
    """

    backend_name = "pynput"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        try:
            from pynput.keyboard import Controller, Key
        except Exception as exc:
            message = (
                "pynput could not start its keyboard backend. On Linux X11, make sure "
                "DISPLAY points to an X server and python-xlib is installed. On Wayland, "
                "use the wtype or ydotool backend instead."
            )
            raise InjectionError(message) from exc
        self._key = Key
        try:
            self._controller = Controller()
        except Exception as exc:
            raise InjectionError(f"pynput could not create a keyboard controller: {exc}") from exc

    def _inject_text(self, text: str) -> None:
        total = len(text)
        for index, char in enumerate(text):
            try:
                self._controller.type(char)
            except Exception as exc:
                raise InjectionError(f"pynput failed to type character at index {index}: {exc}") from exc
            if index < total - 1:
                self._pace()

    def _send_enter(self) -> None:
        try:
            self._controller.press(self._key.enter)
            self._controller.release(self._key.enter)
        except Exception as exc:
            raise InjectionError(f"pynput failed to press Enter: {exc}") from exc

    def _physical_modifiers_pressed(self) -> bool:
        if sys.platform.startswith("linux"):
            return _x11_modifiers_pressed()
        if sys.platform == "win32":  # pragma: no cover - Windows fallback only
            try:
                user32 = ctypes.windll.user32
                keys = (0x10, 0x11, 0x12, 0x5B, 0x5C)
                return any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in keys)
            except Exception:
                return False
        return False

    def _release_modifiers(self) -> None:
        for name in (
            "ctrl",
            "ctrl_l",
            "ctrl_r",
            "shift",
            "shift_l",
            "shift_r",
            "alt",
            "alt_l",
            "alt_r",
            "alt_gr",
            "cmd",
            "cmd_l",
            "cmd_r",
        ):
            key = getattr(self._key, name, None)
            if key is None:
                continue
            try:
                self._controller.release(key)
            except Exception:
                logger.debug("Could not release modifier %s through pynput", name)


def _x11_modifiers_pressed() -> bool:
    """Query the X11 keymap for physically held modifier keys."""
    global _X11_LIBRARY
    if not os.environ.get("DISPLAY"):
        return False
    try:
        if _X11_LIBRARY is None:
            library_name = ctypes.util.find_library("X11") or "libX11.so.6"
            x11 = ctypes.CDLL(library_name)
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            x11.XCloseDisplay.restype = ctypes.c_int
            x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            x11.XKeysymToKeycode.restype = ctypes.c_ubyte
            x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
            x11.XQueryKeymap.restype = ctypes.c_int
            _X11_LIBRARY = x11
        x11 = _X11_LIBRARY
        display = x11.XOpenDisplay(None)
        if not display:
            return False
        try:
            keymap = (ctypes.c_char * 32)()
            if not x11.XQueryKeymap(display, keymap):
                return False
            raw = bytes(keymap)
            for keysym in _X11_MODIFIER_KEYSYMS:
                keycode = x11.XKeysymToKeycode(display, keysym)
                if keycode and (raw[keycode // 8] >> (keycode % 8)) & 1:
                    return True
            return False
        finally:
            x11.XCloseDisplay(display)
    except Exception:
        logger.debug("X11 modifier query failed", exc_info=True)
        return False


class WtypeInjector(BaseInjector):
    """Wayland injector using wtype's virtual-keyboard protocol via stdin."""

    backend_name = "wtype"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._exe = shutil.which("wtype")
        if not self._exe:
            raise InjectionError(
                "The 'wtype' executable was not found in PATH. Install wtype for "
                "wlroots/Sway/Hyprland/KDE Wayland sessions, or use 'ydotool' on GNOME."
            )

    def _delay_ms(self) -> int:
        return max(0, int(round(self.char_delay_ms)))

    def _run(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout: float = 30.0,
    ) -> None:
        try:
            completed = subprocess.run(
                [self._exe, *args],
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError(f"wtype timed out after {timeout:.1f} seconds") from exc
        except OSError as exc:
            raise InjectionError(f"Could not run wtype: {exc}") from exc
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", errors="replace").strip()
            raise InjectionError(
                f"wtype exited with status {completed.returncode}: {stderr or 'no error output'}. "
                "This compositor may not support the virtual-keyboard protocol; try ydotool."
            )

    def _inject_text(self, text: str) -> None:
        delay = self._delay_ms()
        args = ["-d", str(delay), "-"] if delay > 0 else ["-"]
        timeout = max(30.0, len(text) * max(delay, 1) / 1000.0 + 15.0)
        self._run(args, input_bytes=text.encode("utf-8"), timeout=timeout)

    def _send_enter(self) -> None:
        self._run(["-k", "Return"], timeout=10.0)

    def _release_modifiers(self) -> None:
        args: list[str] = []
        for modifier in _WTYPE_MODIFIER_RELEASES:
            args.extend(["-m", modifier])
        try:
            completed = subprocess.run(
                [self._exe, *args],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=5.0,
                check=False,
            )
            if completed.returncode != 0:
                logger.debug(
                    "wtype modifier-release command exited with status %s",
                    completed.returncode,
                )
        except Exception:
            logger.debug("wtype modifier-release command failed", exc_info=True)


class YdotoolInjector(BaseInjector):
    """Universal Wayland fallback using ydotool's /dev/uinput virtual keyboard."""

    backend_name = "ydotool"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._exe = shutil.which("ydotool")
        if not self._exe:
            raise InjectionError(
                "The 'ydotool' executable was not found in PATH. Install ydotool and "
                "start ydotoold (it needs access to /dev/uinput and, for uinput, root "
                "or the input group)."
            )

    def _delay_ms(self) -> int:
        return max(0, int(round(self.char_delay_ms)))

    def _run(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout: float = 30.0,
    ) -> None:
        try:
            completed = subprocess.run(
                [self._exe, *args],
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError(f"ydotool timed out after {timeout:.1f} seconds") from exc
        except OSError as exc:
            raise InjectionError(f"Could not run ydotool: {exc}") from exc
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", errors="replace").strip()
            raise InjectionError(
                f"ydotool exited with status {completed.returncode}: "
                f"{stderr or 'no error output'}. Make sure ydotoold is running and "
                "/dev/uinput is accessible."
            )

    def _inject_text(self, text: str) -> None:
        delay = self._delay_ms()
        timeout = max(30.0, len(text) * max(delay, 1) / 1000.0 + 15.0)
        self._run(
            ["type", "-d", str(delay), "-f", "-"],
            input_bytes=text.encode("utf-8"),
            timeout=timeout,
        )

    def _send_enter(self) -> None:
        self._run(["key", *_YDOTOOL_ENTER_PRESS_RELEASE], timeout=10.0)

    def _release_modifiers(self) -> None:
        args = ["key", *[f"{code}:0" for code in _YDOTOOL_MODIFIER_RELEASES]]
        try:
            completed = subprocess.run(
                [self._exe, *args],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=5.0,
                check=False,
            )
            if completed.returncode != 0:
                logger.debug(
                    "ydotool modifier-release command exited with status %s",
                    completed.returncode,
                )
        except Exception:
            logger.debug("ydotool modifier-release command failed", exc_info=True)
