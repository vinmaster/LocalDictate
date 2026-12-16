"""Shared injector logic: pacing, modifier guard, and newline safety."""

from __future__ import annotations

import logging
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

_NEWLINE_RUN = re.compile(r"[ \t]*[\r\n]+[ \t]*")
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


class InjectionError(RuntimeError):
    """Raised when text cannot be injected into the focused window."""


def sanitize_newlines(text: str) -> str:
    """Replace each run of line breaks (and surrounding horizontal space) with one space."""
    return _NEWLINE_RUN.sub(" ", text)


def split_on_newlines(text: str) -> list[str]:
    """Split text into lines, treating CRLF, CR, and LF as one separator."""
    return _LINE_BREAK.split(text)


def chunk_text(text: str, chunk_size: int) -> Iterator[str]:
    """Yield chunks of at most ``chunk_size`` Python characters."""
    limit = max(1, int(chunk_size))
    for start in range(0, len(text), limit):
        yield text[start : start + limit]


def utf16_unit_count(char: str) -> int:
    """Return the number of UTF-16 code units needed for one Python character."""
    return 2 if ord(char) > 0xFFFF else 1


def chunk_text_utf16(text: str, max_units: int) -> Iterator[str]:
    """Yield chunks of at most ``max_units`` UTF-16 code units.

    Supplementary characters are never split across chunks. If ``max_units`` is
    smaller than one character, that character is still emitted as its own chunk.
    """
    limit = max(1, int(max_units))
    chunk: list[str] = []
    units = 0
    for char in text:
        char_units = utf16_unit_count(char)
        if chunk and units + char_units > limit:
            yield "".join(chunk)
            chunk = []
            units = 0
        chunk.append(char)
        units += char_units
    if chunk:
        yield "".join(chunk)


class BaseInjector(ABC):
    """Abstract text injector that never touches the system clipboard.

    Subclasses implement direct Unicode injection for one OS backend. The base
    class handles four cross-cutting concerns:

    * modifier-release synchronization before typing;
    * optional newline sanitization;
    * splitting explicit line breaks into dedicated Enter key events;
    * configurable pacing between chunks and lines.
    """

    backend_name = "base"

    def __init__(
        self,
        *,
        char_delay_ms: float = 2.0,
        chunk_size: int = 16,
        modifier_release_timeout_ms: int = 500,
        sanitize_newlines: bool = True,
    ) -> None:
        self.char_delay_ms = max(0.0, float(char_delay_ms))
        self.chunk_size = max(1, int(chunk_size))
        self.modifier_release_timeout_ms = max(0, int(modifier_release_timeout_ms))
        self.sanitize_newlines = bool(sanitize_newlines)
        self._modifier_provider: Callable[[], bool] | None = None
        self._inject_lock = threading.Lock()

    def set_modifier_state_provider(self, provider: Callable[[], bool] | None) -> None:
        """Set an optional callable that reports whether any physical modifier is held."""
        self._modifier_provider = provider

    def sanitize(self, text: str) -> str:
        """Apply the configured newline policy."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if self.sanitize_newlines:
            return sanitize_newlines(text)
        return text

    def inject(self, text: str) -> None:
        """Inject ``text`` into the focused window, preserving focus and clipboard."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        cleaned = self.sanitize(text)
        if not cleaned:
            return

        with self._inject_lock:
            self.wait_for_modifiers_released()
            segments = split_on_newlines(cleaned)
            for index, segment in enumerate(segments):
                if segment:
                    self._inject_text(segment)
                has_more = index < len(segments) - 1
                if has_more:
                    if segment:
                        self._pace()
                    self._send_enter()
                    if any(segments[index + 1 :]):
                        self._pace()

    def wait_for_modifiers_released(self) -> None:
        """Wait for physical modifiers to clear, then release any that remain held."""
        if not self._modifiers_pressed():
            return

        timeout_seconds = self.modifier_release_timeout_ms / 1000.0
        deadline = time.monotonic() + timeout_seconds
        logger.info("Waiting for physical modifier keys to be released")
        while self._modifiers_pressed() and time.monotonic() < deadline:
            time.sleep(0.01)

        if self._modifiers_pressed():
            logger.warning(
                "Modifier keys still held after %d ms; sending synthetic key-up events",
                self.modifier_release_timeout_ms,
            )
            try:
                self._release_modifiers()
            except Exception:  # pragma: no cover - backend specific
                logger.warning("Could not send synthetic modifier release", exc_info=True)
            # Give the target application a moment to process the key-up events.
            time.sleep(0.01)

    def _modifiers_pressed(self) -> bool:
        """Return True if the listener or the OS reports a held modifier key."""
        provider = self._modifier_provider
        if provider is not None:
            try:
                if provider():
                    return True
            except Exception:  # pragma: no cover - defensive
                logger.debug("Modifier state provider failed", exc_info=True)
        try:
            return bool(self._physical_modifiers_pressed())
        except Exception:  # pragma: no cover - backend specific
            logger.debug("Physical modifier query failed", exc_info=True)
            return False

    def _physical_modifiers_pressed(self) -> bool:
        """Backend hook: query the OS for physically held modifier keys."""
        return False

    def _release_modifiers(self) -> None:
        """Backend hook: emit key-up events for modifier keys."""
        return None

    def _pace(self) -> None:
        delay_seconds = self.char_delay_ms / 1000.0
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    @abstractmethod
    def _inject_text(self, text: str) -> None:
        """Inject text that contains no line-break characters."""

    @abstractmethod
    def _send_enter(self) -> None:
        """Emit one Enter/Return key press for an explicitly enabled newline."""

    def close(self) -> None:
        """Release backend resources, if any."""
        return None
