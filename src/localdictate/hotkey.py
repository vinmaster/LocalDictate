"""Global hotkey listeners and the thread-safe dictation state machine."""

from __future__ import annotations

import logging
import queue
import select
import sys
import threading
import time
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any

from .config import AppConfig, HotkeyConfig
from .injectors import session_type

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .audio import AudioFeedback, AudioRecorder
    from .injectors.base import BaseInjector
    from .transcriber import Transcriber

logger = logging.getLogger(__name__)


class HotkeyError(RuntimeError):
    """Raised when a global hotkey listener cannot be configured or started."""


class HotkeyEvent(Enum):
    """Events emitted by hotkey listeners to the daemon."""

    TOGGLE = "toggle"
    HOLD_DOWN = "hold_down"
    HOLD_UP = "hold_up"
    CANCEL = "cancel"


class State(Enum):
    """States of the dictation finite state machine."""

    IDLE = "IDLE"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"
    INJECTING = "INJECTING"


EventCallback = Callable[[HotkeyEvent], None]


class _HotkeyMatcher:
    """Thread-safe edge detector turning key press/release streams into events."""

    def __init__(
        self,
        combo_keys: set[Any] | frozenset[Any],
        cancel_key: Any,
        mode: str,
        on_event: EventCallback,
        modifier_keys: set[Any] | frozenset[Any],
    ) -> None:
        if not combo_keys:
            raise HotkeyError("Hotkey combination must contain at least one key")
        if cancel_key in combo_keys:
            raise HotkeyError("The cancel key must not be part of the hotkey combination")
        self._combo = frozenset(combo_keys)
        self._cancel = cancel_key
        self._mode = mode
        self._on_event = on_event
        self._modifiers = frozenset(modifier_keys)
        self._lock = threading.Lock()
        self._down: set[Any] = set()
        self._combo_active = False

    def press(self, key: Any) -> None:
        events: list[HotkeyEvent] = []
        with self._lock:
            if key in self._down:
                # Auto-repeat of an already held key must not retrigger.
                return
            self._down.add(key)
            if key == self._cancel:
                events.append(HotkeyEvent.CANCEL)
            elif self._combo.issubset(self._down) and not self._combo_active:
                self._combo_active = True
                events.append(
                    HotkeyEvent.TOGGLE if self._mode == "toggle" else HotkeyEvent.HOLD_DOWN
                )
        self._dispatch(events)

    def release(self, key: Any) -> None:
        events: list[HotkeyEvent] = []
        with self._lock:
            self._down.discard(key)
            if self._combo_active and not self._combo.issubset(self._down):
                self._combo_active = False
                if self._mode == "hold":
                    events.append(HotkeyEvent.HOLD_UP)
        self._dispatch(events)

    def any_modifier_pressed(self) -> bool:
        with self._lock:
            return bool(self._down & self._modifiers)

    def _dispatch(self, events: list[HotkeyEvent]) -> None:
        for event in events:
            try:
                self._on_event(event)
            except Exception:  # pragma: no cover - callback is defensive
                logger.exception("Hotkey callback failed for %s", event)


# ---------------------------------------------------------------------------
# pynput listener (Windows, macOS, Linux X11)
# ---------------------------------------------------------------------------


class PynputHotkeyListener:
    """Global keyboard listener built on pynput's platform hooks."""

    backend_name = "pynput"

    def __init__(self, config: HotkeyConfig, on_event: EventCallback) -> None:
        try:
            from pynput.keyboard import HotKey, Key, Listener
        except Exception as exc:
            message = (
                "pynput could not start its global keyboard listener. On Linux X11, "
                "make sure DISPLAY is set and python-xlib is installed. On Wayland, "
                "LocalDictate uses evdev automatically."
            )
            raise HotkeyError(message) from exc
        try:
            parsed_combo = HotKey.parse(config.combination)
            parsed_cancel = HotKey.parse(config.cancel_key)
        except ValueError as exc:
            raise HotkeyError(
                f"Invalid hotkey '{config.combination}' or cancel key '{config.cancel_key}': {exc}"
            ) from exc
        if len(parsed_cancel) != 1:
            raise HotkeyError("The cancel key must be a single key, for example '<esc>'")

        modifier_keys = {
            key
            for key in (
                getattr(Key, "ctrl", None),
                getattr(Key, "shift", None),
                getattr(Key, "alt", None),
                getattr(Key, "alt_gr", None),
                getattr(Key, "cmd", None),
            )
            if key is not None
        }
        self._matcher = _HotkeyMatcher(
            set(parsed_combo),
            parsed_cancel[0],
            config.mode,
            on_event,
            modifier_keys,
        )
        self._listener_cls = Listener
        self._listener: Any | None = None

    def start(self) -> None:
        if self._listener is not None:
            return
        try:
            self._listener = self._listener_cls(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.start()
        except Exception as exc:
            self._listener = None
            raise HotkeyError(f"Could not start the global hotkey listener: {exc}") from exc
        logger.info("Global hotkey listener started (pynput)")

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is None:
            return
        try:
            listener.stop()
        except Exception:
            logger.debug("pynput listener stop failed", exc_info=True)
        try:
            listener.join(timeout=1.0)
        except Exception:
            logger.debug("pynput listener join failed", exc_info=True)

    def any_modifier_pressed(self) -> bool:
        return self._matcher.any_modifier_pressed()

    def _on_press(self, key: Any, injected: bool = False) -> None:
        if injected:
            return
        self._matcher.press(self._canonical(key))

    def _on_release(self, key: Any, injected: bool = False) -> None:
        if injected:
            return
        self._matcher.release(self._canonical(key))

    def _canonical(self, key: Any) -> Any:
        listener = self._listener
        if listener is None:
            return key
        try:
            return listener.canonical(key)
        except Exception:
            logger.debug("Could not canonicalize key %r", key, exc_info=True)
            return key


# ---------------------------------------------------------------------------
# evdev listener (Linux Wayland)
# ---------------------------------------------------------------------------

_EVDEV_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "shift": "shift",
    "shift_l": "shift",
    "shift_r": "shift",
    "alt": "alt",
    "alt_l": "alt",
    "alt_r": "alt",
    "alt_gr": "alt",
    "altgr": "alt",
    "cmd": "meta",
    "cmd_l": "meta",
    "cmd_r": "meta",
    "command": "meta",
    "super": "meta",
    "win": "meta",
    "meta": "meta",
    "logo": "meta",
    "esc": "esc",
    "escape": "esc",
    "space": "space",
    "spacebar": "space",
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "backspace": "backspace",
    "delete": "delete",
    "insert": "insert",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "page_up": "pageup",
    "pagedown": "pagedown",
    "page_down": "pagedown",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "caps_lock": "caps_lock",
    "capslock": "caps_lock",
    "caps": "caps_lock",
    "print": "print",
    "printscreen": "print",
    "pause": "pause",
}

_EVDEV_MODIFIER_TOKENS = frozenset({"ctrl", "shift", "alt", "meta"})


def _parse_evdev_token(raw: str) -> str:
    token = raw.strip()
    if len(token) > 2 and token.startswith("<") and token.endswith(">"):
        token = token[1:-1].strip()
    token = token.lower()
    if len(token) == 1:
        return token
    return _EVDEV_ALIASES.get(token, token)


def _parse_evdev_combo(raw: str) -> list[str]:
    return [_parse_evdev_token(part) for part in raw.split("+")]


def _build_evdev_keymap(ecodes: Any) -> dict[int, str]:
    keys = ecodes
    mapping: dict[int, str] = {
        keys.KEY_LEFTCTRL: "ctrl",
        keys.KEY_RIGHTCTRL: "ctrl",
        keys.KEY_LEFTSHIFT: "shift",
        keys.KEY_RIGHTSHIFT: "shift",
        keys.KEY_LEFTALT: "alt",
        keys.KEY_RIGHTALT: "alt",
        keys.KEY_LEFTMETA: "meta",
        keys.KEY_RIGHTMETA: "meta",
        keys.KEY_ESC: "esc",
        keys.KEY_SPACE: "space",
        keys.KEY_ENTER: "enter",
        keys.KEY_TAB: "tab",
        keys.KEY_BACKSPACE: "backspace",
        keys.KEY_DELETE: "delete",
        keys.KEY_INSERT: "insert",
        keys.KEY_HOME: "home",
        keys.KEY_END: "end",
        keys.KEY_PAGEUP: "pageup",
        keys.KEY_PAGEDOWN: "pagedown",
        keys.KEY_UP: "up",
        keys.KEY_DOWN: "down",
        keys.KEY_LEFT: "left",
        keys.KEY_RIGHT: "right",
        keys.KEY_CAPSLOCK: "caps_lock",
        keys.KEY_SYSRQ: "print",
        keys.KEY_PAUSE: "pause",
        keys.KEY_MINUS: "-",
        keys.KEY_EQUAL: "=",
        keys.KEY_LEFTBRACE: "[",
        keys.KEY_RIGHTBRACE: "]",
        keys.KEY_SEMICOLON: ";",
        keys.KEY_APOSTROPHE: "'",
        keys.KEY_GRAVE: "`",
        keys.KEY_BACKSLASH: "\\",
        keys.KEY_COMMA: ",",
        keys.KEY_DOT: ".",
        keys.KEY_SLASH: "/",
    }
    for letter in "abcdefghijklmnopqrstuvwxyz":
        code = getattr(keys, f"KEY_{letter.upper()}", None)
        if code is not None:
            mapping[code] = letter
    for digit in "0123456789":
        code = getattr(keys, f"KEY_{digit}", None)
        if code is not None:
            mapping[code] = digit
    for number in range(1, 25):
        code = getattr(keys, f"KEY_F{number}", None)
        if code is not None:
            mapping[code] = f"f{number}"
    return mapping


class EvdevHotkeyListener:
    """Wayland-compatible global listener reading /dev/input/event* with evdev."""

    backend_name = "evdev"

    def __init__(self, config: HotkeyConfig, on_event: EventCallback) -> None:
        try:
            import evdev
            from evdev import InputDevice, ecodes
        except Exception as exc:
            raise HotkeyError(
                "Wayland global hotkeys require the 'evdev' Python package and read "
                "access to /dev/input/event*. Install evdev and add your user to the "
                "'input' group, then log out and back in."
            ) from exc
        self._evdev = evdev
        self._InputDevice = InputDevice
        self._ecodes = ecodes
        self._keymap = _build_evdev_keymap(ecodes)
        self._supported_tokens = set(self._keymap.values())

        combo_tokens = _parse_evdev_combo(config.combination)
        cancel_token = _parse_evdev_token(config.cancel_key)
        for token in [*combo_tokens, cancel_token]:
            if token not in self._supported_tokens:
                raise HotkeyError(
                    f"Hotkey token {token!r} is not supported by the Wayland evdev listener. "
                    "Use letter, digit, function, arrow, or named keys."
                )

        self._matcher = _HotkeyMatcher(
            set(combo_tokens),
            cancel_token,
            config.mode,
            on_event,
            _EVDEV_MODIFIER_TOKENS,
        )
        self._config = config
        self._devices: list[Any] = []
        self._discovery_paths: dict[str, Any] = {}
        self._device_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        with self._device_lock:
            self._discover_devices(initial=True)
            if not self._devices:
                raise HotkeyError(
                    "No readable keyboard devices were found under /dev/input. Add your "
                    "user to the 'input' group (then log out and back in) so LocalDictate "
                    "can listen for the global hotkey on Wayland."
                )
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="localdictate-evdev-hotkeys",
            daemon=True,
        )
        self._thread.start()
        logger.info("Global hotkey listener started (evdev Wayland)")

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        with self._device_lock:
            for device in self._devices:
                self._close_device(device)
            self._devices = []
            self._discovery_paths = {}

    def any_modifier_pressed(self) -> bool:
        return self._matcher.any_modifier_pressed()

    # -- Device management --------------------------------------------------

    def _open_and_check(self, path: str) -> Any | None:
        ecodes = self._ecodes
        try:
            device = self._InputDevice(path)
        except Exception:
            return None
        try:
            capabilities = device.capabilities()
            key_caps = set(capabilities.get(ecodes.EV_KEY, ()))
            required = {ecodes.KEY_A, ecodes.KEY_Z, ecodes.KEY_SPACE, ecodes.KEY_ENTER}
            if not required.issubset(key_caps):
                device.close()
                return None
        except Exception:
            self._close_device(device)
            return None
        return device

    def _discover_devices(self, *, initial: bool = False) -> None:
        try:
            paths = list(self._evdev.list_devices())
        except Exception as exc:
            if initial:
                raise HotkeyError(f"Could not enumerate /dev/input devices: {exc}") from exc
            logger.debug("Could not enumerate /dev/input devices: %s", exc)
            return
        current_paths = set(self._discovery_paths)
        new_paths = set(paths) - current_paths
        added: list[Any] = []
        for path in sorted(new_paths):
            device = self._open_and_check(path)
            if device is not None:
                self._discovery_paths[path] = device
                added.append(device)
        self._devices.extend(added)

    def _remove_device(self, device: Any) -> None:
        path = getattr(device, "path", None)
        if path in self._discovery_paths:
            self._discovery_paths.pop(path, None)
        try:
            self._devices.remove(device)
        except ValueError:
            pass
        self._close_device(device)

    @staticmethod
    def _close_device(device: Any) -> None:
        try:
            device.close()
        except Exception:
            pass

    def _run(self) -> None:
        next_rescan = time.monotonic() + 2.0
        while not self._stop_event.is_set():
            with self._device_lock:
                devices = list(self._devices)
            if not devices:
                if time.monotonic() >= next_rescan:
                    try:
                        with self._device_lock:
                            self._discover_devices()
                    except Exception:
                        logger.debug("evdev rediscovery failed", exc_info=True)
                    next_rescan = time.monotonic() + 2.0
                self._stop_event.wait(0.2)
                continue

            try:
                ready, _, _ = select.select(devices, [], [], 0.2)
            except (OSError, ValueError):
                ready = []
                for device in devices:
                    if not getattr(device, "fd", 1) >= 0:
                        with self._device_lock:
                            self._remove_device(device)

            for device in ready:
                try:
                    events = list(device.read())
                except BlockingIOError:
                    continue
                except OSError as exc:
                    logger.warning("Keyboard device disconnected (%s); rescanning", exc)
                    with self._device_lock:
                        self._remove_device(device)
                    continue
                for event in events:
                    if event.type == self._ecodes.EV_KEY:
                        self._handle_key_event(int(event.code), int(event.value))

            if time.monotonic() >= next_rescan:
                try:
                    with self._device_lock:
                        self._discover_devices()
                except Exception:
                    logger.debug("evdev rediscovery failed", exc_info=True)
                next_rescan = time.monotonic() + 2.0

    def _handle_key_event(self, code: int, value: int) -> None:
        token = self._keymap.get(code)
        if token is None:
            return
        if value == 1:
            self._matcher.press(token)
        elif value == 0:
            self._matcher.release(token)
        # value == 2 is kernel auto-repeat and is ignored.


# ---------------------------------------------------------------------------
# Listener factory
# ---------------------------------------------------------------------------


def create_hotkey_listener(
    config: HotkeyConfig,
    on_event: EventCallback,
) -> PynputHotkeyListener | EvdevHotkeyListener:
    """Create the platform-appropriate global hotkey listener."""
    if sys.platform.startswith("linux") and session_type() == "wayland":
        return EvdevHotkeyListener(config, on_event)
    return PynputHotkeyListener(config, on_event)


# ---------------------------------------------------------------------------
# Dictation daemon / finite state machine
# ---------------------------------------------------------------------------


class DictationDaemon:
    """Coordinates recording, transcription, and injection in a worker thread."""

    def __init__(
        self,
        config: AppConfig,
        recorder: "AudioRecorder",
        transcriber: "Transcriber",
        injector: "BaseInjector",
        *,
        feedback: "AudioFeedback | None" = None,
        debug_transcripts: bool = False,
        listener_factory: Callable[[HotkeyConfig, EventCallback], Any] | None = None,
    ) -> None:
        self.config = config
        self.recorder = recorder
        self.transcriber = transcriber
        self.injector = injector
        self.feedback = feedback
        self.debug_transcripts = bool(debug_transcripts)
        self._listener_factory = listener_factory or create_hotkey_listener

        self._state = State.IDLE
        self._state_lock = threading.Lock()
        self._events: queue.Queue[HotkeyEvent | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._listener: Any | None = None
        self._worker: threading.Thread | None = None
        self._started = False

    @property
    def state(self) -> State:
        with self._state_lock:
            return self._state

    # -- Lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Start the hotkey listener and the worker thread."""
        if self._started:
            return
        self._stop_event.clear()
        listener = self._listener_factory(self.config.hotkey, self._on_hotkey_event)
        try:
            listener.start()
        except Exception:
            try:
                listener.stop()
            except Exception:
                pass
            raise
        self._listener = listener
        if hasattr(listener, "any_modifier_pressed"):
            self.injector.set_modifier_state_provider(listener.any_modifier_pressed)

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="localdictate-worker",
            daemon=True,
        )
        self._worker.start()
        self._started = True
        logger.info(
            "Dictation ready: hotkey=%s mode=%s cancel=%s",
            self.config.hotkey.combination,
            self.config.hotkey.mode,
            self.config.hotkey.cancel_key,
        )

    def run_forever(self) -> None:
        """Start the daemon and block until stopped or interrupted."""
        self.start()
        try:
            while not self._stop_event.wait(0.5):
                pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the listener and worker, and release audio resources."""
        self._stop_event.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                logger.debug("Hotkey listener stop failed", exc_info=True)
        try:
            self._events.put_nowait(None)
        except queue.Full:  # pragma: no cover - unbounded queue
            pass

        worker = self._worker
        self._worker = None
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=3.0)
            if worker.is_alive():
                logger.warning("Dictation worker did not stop within 3 seconds")
        try:
            self.recorder.close()
        except Exception:
            logger.debug("Recorder close failed", exc_info=True)
        if self.feedback is not None:
            try:
                self.feedback.close()
            except Exception:
                logger.debug("Feedback close failed", exc_info=True)
        try:
            self.injector.close()
        except Exception:
            logger.debug("Injector close failed", exc_info=True)
        was_started = self._started
        self._started = False
        with self._state_lock:
            self._state = State.IDLE
            self._drain_events()
        if was_started:
            logger.info("Dictation stopped")

    # -- Event intake and state transitions ---------------------------------

    def _on_hotkey_event(self, event: HotkeyEvent) -> None:
        """Listener callback; accepts events only in IDLE or RECORDING."""
        with self._state_lock:
            if self._stop_event.is_set():
                return
            state = self._state
            # In IDLE, keep HOLD_UP/CANCEL in sequence so a quick push-to-talk
            # tap (down + up queued before the worker wakes) is not lost. The
            # worker ignores them while idle. During TRANSCRIBING/INJECTING all
            # hotkey activity is dropped so stale releases cannot affect the
            # next recording.
            if state in (State.IDLE, State.RECORDING):
                self._events.put_nowait(event)

    def _drain_events(self) -> None:
        """Discard queued hotkey events. Caller must hold ``_state_lock``."""
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return

    def _begin_busy_transition(self, expected: State, new: State) -> bool:
        with self._state_lock:
            if self._state is not expected:
                return False
            self._state = new
            self._drain_events()
            return True

    def _return_to_idle(self) -> None:
        with self._state_lock:
            self._state = State.IDLE
            self._drain_events()

    # -- Worker loop --------------------------------------------------------

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event = self._events.get(timeout=0.25)
            except queue.Empty:
                continue
            if event is None:
                continue
            if event not in (HotkeyEvent.TOGGLE, HotkeyEvent.HOLD_DOWN):
                if self.state is State.IDLE:
                    continue
            try:
                self._run_cycle(event)
            except Exception:
                logger.exception("Unexpected dictation error; returning to IDLE")
                try:
                    self.recorder.abort()
                except Exception:
                    logger.debug("Recorder abort after error failed", exc_info=True)
                self._return_to_idle()

    def _run_cycle(self, trigger: HotkeyEvent) -> None:
        expected_trigger = (
            HotkeyEvent.TOGGLE
            if self.config.hotkey.mode == "toggle"
            else HotkeyEvent.HOLD_DOWN
        )
        if trigger is not expected_trigger:
            return

        with self._state_lock:
            if self._state is not State.IDLE:
                return
            self._state = State.RECORDING

        try:
            self.recorder.start()
        except Exception as exc:
            logger.error("Could not start recording: %s", exc)
            self._return_to_idle()
            return

        self._play_feedback("start")
        stop_reason = "hotkey"

        # RECORDING: wait for the toggle key, PTT release, Escape, auto-stop,
        # or daemon shutdown.
        while True:
            if self._stop_event.is_set():
                try:
                    self.recorder.abort()
                except Exception:
                    logger.debug("Recorder abort during shutdown failed", exc_info=True)
                self._return_to_idle()
                return
            try:
                event = self._events.get(timeout=0.02)
            except queue.Empty:
                if getattr(self.recorder, "auto_stop_requested", False):
                    stop_reason = "silence-auto-stop"
                    break
                continue

            if event is HotkeyEvent.CANCEL:
                try:
                    self.recorder.abort()
                except Exception as exc:
                    logger.warning("Could not abort recording cleanly: %s", exc)
                self._play_feedback("cancel")
                logger.info("Recording cancelled with %s", self.config.hotkey.cancel_key)
                self._return_to_idle()
                return

            if self.config.hotkey.mode == "toggle" and event is HotkeyEvent.TOGGLE:
                stop_reason = "toggle"
                break
            if self.config.hotkey.mode == "hold" and event is HotkeyEvent.HOLD_UP:
                stop_reason = "push-to-talk release"
                break
            # Ignore stale/unrelated events from the other mode.

        try:
            audio = self.recorder.stop()
        except Exception as exc:
            logger.error("Could not finish recording: %s", exc)
            self._return_to_idle()
            return

        self._play_feedback("stop")
        if not self._begin_busy_transition(State.RECORDING, State.TRANSCRIBING):
            return

        # Imported lazily to keep module import light for CLI help/doctor.
        from .audio import resample_to_whisper, validate_audio

        audio_config = self.config.audio
        ok, detail = validate_audio(audio, audio_config.sample_rate, audio_config)
        if not ok:
            logger.info("Recording discarded (%s; stop=%s)", detail, stop_reason)
            self._return_to_idle()
            return

        logger.info("Recording complete (%s; stop=%s); transcribing", detail, stop_reason)
        whisper_audio = resample_to_whisper(audio, audio_config.sample_rate)
        try:
            text = self.transcriber.transcribe(
                whisper_audio,
                sanitize_newlines=self.config.injection.sanitize_newlines,
            )
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            self._return_to_idle()
            return

        if not text or not text.strip():
            logger.info("No speech was transcribed")
            self._return_to_idle()
            return

        if self._stop_event.is_set():
            self._return_to_idle()
            return

        if self.debug_transcripts:
            logger.info("Transcript (%d characters): %s", len(text), text)
        else:
            logger.info("Transcribed %d characters", len(text))

        if not self._begin_busy_transition(State.TRANSCRIBING, State.INJECTING):
            return

        try:
            self.injector.inject(text)
            logger.info("Text injected into the focused window")
        except Exception as exc:
            logger.error("Text injection failed: %s", exc)
        finally:
            self._return_to_idle()

    def _play_feedback(self, event: str) -> None:
        if self.feedback is None:
            return
        try:
            self.feedback.play(event)  # type: ignore[arg-type]
        except Exception:
            logger.debug("Audio feedback failed", exc_info=True)


__all__ = [
    "DictationDaemon",
    "EvdevHotkeyListener",
    "HotkeyError",
    "HotkeyEvent",
    "PynputHotkeyListener",
    "State",
    "create_hotkey_listener",
]
