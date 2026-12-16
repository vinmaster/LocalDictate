"""macOS text injection via Quartz CGEventKeyboardSetUnicodeString."""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any

from .base import BaseInjector, InjectionError, chunk_text_utf16

logger = logging.getLogger(__name__)

_IS_MACOS = sys.platform == "darwin"

# macOS virtual key codes for modifier keys (left/right variants).
_MODIFIER_KEYCODES = (56, 60, 59, 62, 58, 61, 55, 54)
_RETURN_KEYCODE = 36

# CGEventKeyboardSetUnicodeString accepts at most 20 UTF-16 code units.
_MAX_UNITS_PER_EVENT = 20


def quartz_available() -> bool:
    """Return True when the PyObjC Quartz bindings can be imported."""
    try:
        import Quartz  # noqa: F401
    except Exception:
        return False
    return True


def is_accessibility_trusted() -> bool:
    """Return True when the process has macOS Accessibility permission."""
    try:
        from ApplicationServices import AXIsProcessTrusted  # type: ignore
    except Exception:
        try:
            from Quartz import AXIsProcessTrusted  # type: ignore
        except Exception:
            return False
    try:
        return bool(AXIsProcessTrusted())
    except Exception:
        return False


class MacOSQuartzInjector(BaseInjector):
    """Inject Unicode text in chunks through Quartz HID events."""

    backend_name = "macos_quartz"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if not _IS_MACOS:
            raise InjectionError("The macos_quartz backend is only available on macOS")
        try:
            import Quartz
        except Exception as exc:  # pragma: no cover - only on macOS
            raise InjectionError(
                "pyobjc-framework-Quartz is required for the macos_quartz backend. "
                "Install it with: pip install pyobjc-framework-Quartz"
            ) from exc
        self._quartz: Any = Quartz
        try:
            self._source = Quartz.CGEventSourceCreate(
                Quartz.kCGEventSourceStateHIDSystemState
            )
        except Exception as exc:  # pragma: no cover - only on macOS
            raise InjectionError(f"Could not create a Quartz event source: {exc}") from exc

    def inject(self, text: str) -> None:
        if not self.sanitize(text):
            return
        if not is_accessibility_trusted():
            raise InjectionError(
                "Accessibility permission is required to type text on macOS. "
                "Open System Settings -> Privacy & Security -> Accessibility and enable "
                "the app that runs LocalDictate (Terminal, iTerm, or the Python binary)."
            )
        super().inject(text)

    def _inject_text(self, text: str) -> None:
        max_units = max(1, min(self.chunk_size, _MAX_UNITS_PER_EVENT))
        chunks = list(chunk_text_utf16(text, max_units))
        for index, chunk in enumerate(chunks):
            unit_count = len(chunk.encode("utf-16-le", errors="surrogatepass")) // 2
            for is_down in (True, False):
                event = self._quartz.CGEventCreateKeyboardEvent(self._source, 0, is_down)
                if event is None:
                    raise InjectionError("Quartz could not create a keyboard event")
                self._set_unicode_string(event, chunk, unit_count)
                self._set_no_flags(event)
                self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)
            if index < len(chunks) - 1:
                self._pace()

    def _send_enter(self) -> None:
        for is_down in (True, False):
            event = self._quartz.CGEventCreateKeyboardEvent(
                self._source, _RETURN_KEYCODE, is_down
            )
            if event is None:
                raise InjectionError("Quartz could not create a Return key event")
            self._set_no_flags(event)
            self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)

    def _physical_modifiers_pressed(self) -> bool:
        for keycode in _MODIFIER_KEYCODES:
            if self._quartz.CGEventSourceKeyState(
                self._quartz.kCGEventSourceStateHIDSystemState, keycode
            ):
                return True
        return False

    def _release_modifiers(self) -> None:
        for keycode in _MODIFIER_KEYCODES:
            event = self._quartz.CGEventCreateKeyboardEvent(self._source, keycode, False)
            if event is not None:
                self._set_no_flags(event)
                self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)

    # -- Quartz helpers -----------------------------------------------------

    def _set_unicode_string(self, event: Any, chunk: str, unit_count: int) -> None:
        try:
            # Modern PyObjC converts the Python string to a UniChar buffer using
            # the explicit UTF-16 code-unit count.
            self._quartz.CGEventKeyboardSetUnicodeString(event, unit_count, chunk)
            return
        except (TypeError, ValueError) as first_error:
            first = first_error
        try:
            encoded = chunk.encode("utf-16-le", errors="surrogatepass")
            units = [
                int.from_bytes(encoded[offset : offset + 2], "little")
                for offset in range(0, len(encoded), 2)
            ]
            array_type = ctypes.c_uint16 * unit_count
            buffer = array_type(*units)
            self._quartz.CGEventKeyboardSetUnicodeString(event, unit_count, buffer)
        except Exception as exc:  # pragma: no cover - only on macOS
            raise InjectionError(
                f"CGEventKeyboardSetUnicodeString failed: {first}; fallback failed: {exc}"
            ) from exc

    def _set_no_flags(self, event: Any) -> None:
        try:
            self._quartz.CGEventSetFlags(event, 0)
        except Exception:  # pragma: no cover - older PyObjC
            pass
