"""Injector factory: selects the best zero-clipboard backend for this OS/session."""

from __future__ import annotations

import logging
import os
import shutil
import sys

from ..config import InjectionConfig
from .base import (
    BaseInjector,
    InjectionError,
    chunk_text,
    chunk_text_utf16,
    sanitize_newlines,
    split_on_newlines,
    utf16_unit_count,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BaseInjector",
    "InjectionError",
    "create_injector",
    "get_injector",
    "select_backend_name",
    "session_type",
    "desktop_environment",
    "chunk_text",
    "chunk_text_utf16",
    "sanitize_newlines",
    "split_on_newlines",
    "utf16_unit_count",
]


def session_type() -> str:
    """Detect the Linux display server session type."""
    xdg_session = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
    if xdg_session:
        return xdg_session
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def desktop_environment() -> str:
    """Return a lower-case desktop identifier for Linux diagnostics."""
    value = (
        os.environ.get("XDG_CURRENT_DESKTOP")
        or os.environ.get("DESKTOP_SESSION")
        or os.environ.get("XDG_SESSION_DESKTOP")
        or ""
    )
    return value.strip().lower()


def _quartz_available() -> bool:
    from .macos import quartz_available

    return quartz_available()


def _auto_backend_name() -> str:
    if sys.platform == "win32":
        return "win32_unicode"
    if sys.platform == "darwin":
        return "macos_quartz" if _quartz_available() else "pynput"
    if sys.platform.startswith("linux"):
        if session_type() != "wayland":
            return "pynput"
        has_wtype = shutil.which("wtype") is not None
        has_ydotool = shutil.which("ydotool") is not None
        desktop = desktop_environment()
        if "gnome" in desktop:
            preferred = ("ydotool", "wtype")
        else:
            preferred = ("wtype", "ydotool")
        availability = {"wtype": has_wtype, "ydotool": has_ydotool}
        for candidate in preferred:
            if availability[candidate]:
                return candidate
        raise InjectionError(
            "A Wayland session was detected, but neither 'wtype' nor 'ydotool' is "
            "installed. On GNOME Wayland, install ydotool and start ydotoold. On "
            "wlroots/Sway/Hyprland/KDE, install wtype. Run 'localdictate doctor' for details."
        )
    raise InjectionError(f"Unsupported operating system: {sys.platform}")


def _validate_requested_backend(backend: str) -> None:
    if backend == "win32_unicode" and sys.platform != "win32":
        raise InjectionError("The win32_unicode backend is only available on Windows")
    if backend == "macos_quartz" and sys.platform != "darwin":
        raise InjectionError("The macos_quartz backend is only available on macOS")
    if backend in {"wtype", "ydotool"} and not sys.platform.startswith("linux"):
        raise InjectionError(f"The {backend} backend is only available on Linux")


def select_backend_name(config: InjectionConfig) -> str:
    """Return the backend name chosen for this configuration and host."""
    if config.backend == "auto":
        return _auto_backend_name()
    _validate_requested_backend(config.backend)
    return config.backend


def create_injector(config: InjectionConfig) -> BaseInjector:
    """Create the direct text injector for the current OS and display server."""
    backend = select_backend_name(config)
    _validate_requested_backend(backend)
    kwargs = {
        "char_delay_ms": config.char_delay_ms,
        "chunk_size": config.chunk_size,
        "modifier_release_timeout_ms": config.modifier_release_timeout_ms,
        "sanitize_newlines": config.sanitize_newlines,
    }

    if backend == "win32_unicode":
        from .win32 import Win32UnicodeInjector

        return Win32UnicodeInjector(**kwargs)

    if backend == "macos_quartz":
        from .macos import MacOSQuartzInjector

        return MacOSQuartzInjector(**kwargs)

    if backend == "pynput":
        from .linux import PynputInjector

        return PynputInjector(**kwargs)

    if backend == "wtype":
        from .linux import WtypeInjector

        return WtypeInjector(**kwargs)

    if backend == "ydotool":
        from .linux import YdotoolInjector

        return YdotoolInjector(**kwargs)

    raise InjectionError(f"Unknown injection backend: {backend!r}")


# Friendly alias for callers that prefer a getter-style factory name.
get_injector = create_injector
