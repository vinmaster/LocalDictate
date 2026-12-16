from __future__ import annotations

import logging
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from localdictate.audio import AudioDeviceError
from localdictate.config import AppConfig, AudioConfig, HotkeyConfig, InjectionConfig
from localdictate.hotkey import (
    DictationDaemon,
    EvdevHotkeyListener,
    HotkeyError,
    HotkeyEvent,
    PynputHotkeyListener,
    State,
    _HotkeyMatcher,
    _parse_evdev_token,
)
from localdictate.transcriber import TranscriptionError


# ---------------------------------------------------------------------------
# Matcher tests (backend-independent)
# ---------------------------------------------------------------------------


def _make_matcher(mode: str = "toggle") -> tuple[_HotkeyMatcher, list[HotkeyEvent]]:
    events: list[HotkeyEvent] = []
    matcher = _HotkeyMatcher(
        {"ctrl", "shift", "space"},
        "esc",
        mode,
        events.append,
        {"ctrl", "shift", "alt", "meta"},
    )
    return matcher, events


def test_toggle_matcher_triggers_once_per_combo_press() -> None:
    matcher, events = _make_matcher()
    matcher.press("ctrl")
    matcher.press("shift")
    assert events == []
    matcher.press("space")
    assert events == [HotkeyEvent.TOGGLE]
    matcher.press("space")  # auto-repeat does not retrigger
    assert events == [HotkeyEvent.TOGGLE]
    matcher.release("space")
    matcher.press("space")
    assert events == [HotkeyEvent.TOGGLE, HotkeyEvent.TOGGLE]
    matcher.release("space")
    matcher.release("shift")
    matcher.release("ctrl")
    assert matcher.any_modifier_pressed() is False


def test_matcher_tracks_modifier_state_for_release_guard() -> None:
    matcher, _events = _make_matcher()
    assert matcher.any_modifier_pressed() is False
    matcher.press("ctrl")
    assert matcher.any_modifier_pressed() is True
    matcher.press("x")
    assert matcher.any_modifier_pressed() is True
    matcher.release("ctrl")
    assert matcher.any_modifier_pressed() is False


def test_matcher_triggers_even_when_extra_keys_are_held() -> None:
    matcher, events = _make_matcher()
    matcher.press("alt")
    matcher.press("ctrl")
    matcher.press("shift")
    matcher.press("space")
    assert events == [HotkeyEvent.TOGGLE]
    matcher.release("alt")  # releasing an unrelated key does not retrigger
    assert events == [HotkeyEvent.TOGGLE]
    matcher.release("space")
    matcher.release("shift")
    matcher.release("ctrl")
    assert events == [HotkeyEvent.TOGGLE]

    matcher.press("ctrl")
    matcher.press("shift")
    matcher.press("space")
    assert events == [HotkeyEvent.TOGGLE, HotkeyEvent.TOGGLE]


def test_hold_matcher_emits_down_on_press_and_up_on_first_release() -> None:
    matcher, events = _make_matcher("hold")
    matcher.press("ctrl")
    matcher.press("shift")
    matcher.press("space")
    assert events == [HotkeyEvent.HOLD_DOWN]
    matcher.release("shift")
    assert events == [HotkeyEvent.HOLD_DOWN, HotkeyEvent.HOLD_UP]
    matcher.release("ctrl")
    matcher.release("space")
    assert events == [HotkeyEvent.HOLD_DOWN, HotkeyEvent.HOLD_UP]

    matcher.press("ctrl")
    matcher.press("shift")
    matcher.press("space")
    assert events == [HotkeyEvent.HOLD_DOWN, HotkeyEvent.HOLD_UP, HotkeyEvent.HOLD_DOWN]


def test_cancel_key_emits_once_and_does_not_trigger_combo() -> None:
    matcher, events = _make_matcher()
    matcher.press("ctrl")
    matcher.press("shift")
    matcher.press("esc")
    assert events == [HotkeyEvent.CANCEL]
    matcher.press("esc")  # auto-repeat of Escape is ignored
    assert events == [HotkeyEvent.CANCEL]
    matcher.release("esc")
    matcher.press("esc")
    assert events == [HotkeyEvent.CANCEL, HotkeyEvent.CANCEL]
    matcher.release("esc")
    matcher.press("space")
    assert events[-1] is HotkeyEvent.TOGGLE


def test_matcher_rejects_empty_combo_and_cancel_in_combo() -> None:
    with pytest.raises(HotkeyError):
        _HotkeyMatcher(set(), "esc", "toggle", lambda _e: None, set())
    with pytest.raises(HotkeyError, match="cancel key"):
        _HotkeyMatcher({"ctrl", "esc"}, "esc", "toggle", lambda _e: None, {"ctrl"})


def test_matcher_survives_callback_exception() -> None:
    events: list[HotkeyEvent] = []

    def callback(event: HotkeyEvent) -> None:
        events.append(event)
        if event is HotkeyEvent.TOGGLE:
            raise RuntimeError("caller bug")

    matcher = _HotkeyMatcher({"ctrl"}, "esc", "toggle", callback, {"ctrl"})
    matcher.press("ctrl")
    matcher.release("ctrl")
    matcher.press("ctrl")
    assert events == [HotkeyEvent.TOGGLE, HotkeyEvent.TOGGLE]


# ---------------------------------------------------------------------------
# pynput hotkey listener (parsing and canonical matching)
# ---------------------------------------------------------------------------


class _FakeCanonicalListener:
    """Mimics pynput.Listener.canonical with the canonical forms it produces."""

    def __init__(self) -> None:
        from pynput.keyboard import Key, KeyCode

        self._mapping = {
            Key.ctrl_l: Key.ctrl,
            Key.ctrl_r: Key.ctrl,
            Key.shift_l: Key.shift,
            Key.shift_r: Key.shift,
            Key.alt_l: Key.alt,
            Key.alt_r: Key.alt,
            Key.space: KeyCode.from_vk(32),
            Key.esc: KeyCode.from_vk(27),
            KeyCode.from_char("A"): KeyCode.from_char("a"),
        }

    def canonical(self, key: Any) -> Any:
        return self._mapping.get(key, key)


needs_desktop_pynput = pytest.mark.skipif(
    sys.platform.startswith("linux"),
    reason="pynput backend tests need a real desktop backend (Windows/macOS); Linux tests run under X11 if needed",
)


@needs_desktop_pynput
def test_pynput_listener_matches_default_combo_and_cancel() -> None:
    from pynput.keyboard import Key

    events: list[HotkeyEvent] = []
    listener = PynputHotkeyListener(HotkeyConfig(), events.append)
    listener._listener = _FakeCanonicalListener()  # type: ignore[assignment]

    listener._on_press(Key.ctrl_l, injected=True)
    listener._on_press(Key.ctrl_l, injected=False)
    listener._on_press(Key.shift_r, injected=False)
    assert events == []
    listener._on_press(Key.space, injected=False)
    assert events == [HotkeyEvent.TOGGLE]
    listener._on_press(Key.esc, injected=False)
    assert events == [HotkeyEvent.TOGGLE, HotkeyEvent.CANCEL]
    listener._on_release(Key.space, injected=False)
    listener._on_press(Key.space, injected=False)
    assert events == [HotkeyEvent.TOGGLE, HotkeyEvent.CANCEL, HotkeyEvent.TOGGLE]
    assert listener.any_modifier_pressed() is True
    listener._on_release(Key.ctrl_l, injected=False)
    listener._on_release(Key.shift_r, injected=False)
    assert listener.any_modifier_pressed() is False


@needs_desktop_pynput
def test_pynput_listener_hold_mode_and_injected_events_are_ignored() -> None:
    from pynput.keyboard import Key

    events: list[HotkeyEvent] = []
    listener = PynputHotkeyListener(HotkeyConfig(mode="hold"), events.append)
    listener._listener = _FakeCanonicalListener()  # type: ignore[assignment]

    for key in (Key.ctrl_l, Key.shift_l, Key.space):
        listener._on_press(key, injected=False)
    assert events == [HotkeyEvent.HOLD_DOWN]
    listener._on_release(Key.ctrl_l, injected=False)
    assert events == [HotkeyEvent.HOLD_DOWN, HotkeyEvent.HOLD_UP]

    # Injected hotkey events must never trigger dictation.
    for key in (Key.ctrl_l, Key.shift_l, Key.space):
        listener._on_press(key, injected=True)
    assert events == [HotkeyEvent.HOLD_DOWN, HotkeyEvent.HOLD_UP]


@needs_desktop_pynput
def test_pynput_listener_reports_invalid_named_keys() -> None:
    with pytest.raises(HotkeyError, match="Invalid hotkey"):
        PynputHotkeyListener(HotkeyConfig(combination="<ctrl>+<notakey>"), lambda _e: None)


def test_create_hotkey_listener_chooses_pynput_on_non_wayland(monkeypatch: pytest.MonkeyPatch) -> None:
    import localdictate.hotkey as hotkey_module

    monkeypatch.setattr(sys, "platform", "win32")
    listener = hotkey_module.create_hotkey_listener(HotkeyConfig(), lambda _e: None)
    assert isinstance(listener, PynputHotkeyListener)


def test_evdev_tokens_are_normalized() -> None:
    assert _parse_evdev_token("<ctrl>") == "ctrl"
    assert _parse_evdev_token("<control>") == "ctrl"
    assert _parse_evdev_token("<shift>") == "shift"
    assert _parse_evdev_token("<cmd>") == "meta"
    assert _parse_evdev_token("<super>") == "meta"
    assert _parse_evdev_token("<esc>") == "esc"
    assert _parse_evdev_token("<space>") == "space"
    assert _parse_evdev_token("A") == "a"
    assert _parse_evdev_token("5") == "5"
    assert _parse_evdev_token("<F12>") == "f12"


def test_evdev_listener_requires_evdev_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "evdev", None)
    with pytest.raises(HotkeyError, match="evdev"):
        EvdevHotkeyListener(HotkeyConfig(), lambda _e: None)


# ---------------------------------------------------------------------------
# DictationDaemon FSM tests with fakes
# ---------------------------------------------------------------------------


class FakeDaemonListener:
    last: "FakeDaemonListener | None" = None

    def __init__(self, config: HotkeyConfig, on_event: Any) -> None:
        self.config = config
        self.on_event = on_event
        self.started = False
        self.stopped = False
        self.modifier = False
        FakeDaemonListener.last = self

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def any_modifier_pressed(self) -> bool:
        return self.modifier


class FakeRecorder:
    def __init__(
        self,
        audio: np.ndarray | None = None,
        *,
        auto_after_start: bool = False,
        start_errors: list[Exception | None] | None = None,
        stop_error: Exception | None = None,
    ) -> None:
        self.audio = (
            np.full(16000, 0.1, dtype=np.float32) if audio is None else np.asarray(audio, dtype=np.float32)
        )
        self.auto_after_start = auto_after_start
        self.start_errors = list(start_errors or [])
        self.stop_error = stop_error
        self.start_count = 0
        self.stop_count = 0
        self.abort_count = 0
        self.close_count = 0
        self.auto_stop_requested = False
        self.is_recording = False

    def start(self) -> None:
        self.start_count += 1
        if self.start_errors:
            error = self.start_errors.pop(0)
            if error is not None:
                raise error
        self.is_recording = True
        self.auto_stop_requested = self.auto_after_start

    def stop(self) -> np.ndarray:
        self.stop_count += 1
        self.is_recording = False
        if self.stop_error is not None:
            raise self.stop_error
        return self.audio

    def abort(self) -> None:
        self.abort_count += 1
        self.is_recording = False
        self.auto_stop_requested = False

    def close(self) -> None:
        self.close_count += 1
        self.is_recording = False


class FakeTranscriber:
    def __init__(
        self,
        text: str = "hello world ",
        *,
        error: Exception | None = None,
        gate: threading.Event | None = None,
    ) -> None:
        self.text = text
        self.error = error
        self.gate = gate
        self.started = threading.Event()
        self.calls = 0
        self.last_audio: np.ndarray | None = None
        self.last_sanitize_newlines: bool | None = None

    def transcribe(self, audio: np.ndarray, *, sanitize_newlines: bool = True) -> str:
        self.calls += 1
        self.last_audio = audio
        self.last_sanitize_newlines = sanitize_newlines
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(3.0), "test gate was not released"
        if self.error is not None:
            raise self.error
        return self.text


class FakeInjector:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.injected: list[str] = []
        self.attempts = 0
        self.provider: Any = None
        self.close_count = 0

    def set_modifier_state_provider(self, provider: Any) -> None:
        self.provider = provider

    def inject(self, text: str) -> None:
        self.attempts += 1
        if self.error is not None:
            raise self.error
        self.injected.append(text)

    def close(self) -> None:
        self.close_count += 1


class FakeFeedback:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.close_count = 0

    def play(self, event: str) -> None:
        self.events.append(event)

    def close(self) -> None:
        self.close_count += 1


def wait_until(predicate: Any, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def harness_factory():
    created: list[Any] = []

    def factory(
        *,
        mode: str = "toggle",
        recorder: FakeRecorder | None = None,
        transcriber: FakeTranscriber | None = None,
        injector: FakeInjector | None = None,
        debug_transcripts: bool = False,
        silence_threshold: float = 0.01,
        sanitize_newlines: bool = True,
        sample_rate: int = 16000,
    ) -> SimpleNamespace:
        config = AppConfig(
            hotkey=HotkeyConfig(mode=mode),
            audio=AudioConfig(silence_rms_threshold=silence_threshold, sample_rate=sample_rate),
            injection=InjectionConfig(sanitize_newlines=sanitize_newlines),
        )
        recorder = recorder or FakeRecorder()
        transcriber = transcriber or FakeTranscriber()
        injector = injector or FakeInjector()
        feedback = FakeFeedback()
        daemon = DictationDaemon(
            config,
            recorder,  # type: ignore[arg-type]
            transcriber,  # type: ignore[arg-type]
            injector,  # type: ignore[arg-type]
            feedback=feedback,  # type: ignore[arg-type]
            debug_transcripts=debug_transcripts,
            listener_factory=lambda cfg, callback: FakeDaemonListener(cfg, callback),
        )
        daemon.start()
        listener = FakeDaemonListener.last
        assert listener is not None
        harness = SimpleNamespace(
            daemon=daemon,
            recorder=recorder,
            transcriber=transcriber,
            injector=injector,
            feedback=feedback,
            listener=listener,
            config=config,
        )
        created.append(harness)
        return harness

    yield factory
    for harness in created:
        harness.daemon.stop()


def toggle_start(h: Any, expected_start: int = 1) -> None:
    """Press the toggle hotkey and wait until recording has started."""
    h.listener.on_event(HotkeyEvent.TOGGLE)
    assert wait_until(
        lambda: h.recorder.start_count == expected_start and h.daemon.state is State.RECORDING
    )


def toggle_stop(h: Any) -> None:
    """Press the toggle hotkey again to finish the current recording."""
    h.listener.on_event(HotkeyEvent.TOGGLE)


def test_toggle_mode_end_to_end(harness_factory: Any) -> None:
    h = harness_factory()
    assert h.listener.started is True
    assert h.daemon.state is State.IDLE
    assert h.injector.provider is not None
    h.listener.modifier = True
    assert h.injector.provider() is True
    h.listener.modifier = False
    assert h.injector.provider() is False

    toggle_start(h)
    assert h.transcriber.calls == 0
    toggle_stop(h)
    assert wait_until(lambda: len(h.injector.injected) == 1)
    assert h.injector.injected == ["hello world "]
    assert h.daemon.state is State.IDLE
    assert h.recorder.start_count == 1
    assert h.recorder.stop_count == 1
    assert h.recorder.abort_count == 0
    assert h.transcriber.calls == 1
    assert h.transcriber.last_audio is not None
    assert h.transcriber.last_audio.size == 16000
    assert h.transcriber.last_sanitize_newlines is True
    assert h.feedback.events == ["start", "stop"]

    # Second cycle works too.
    toggle_start(h, expected_start=2)
    toggle_stop(h)
    assert wait_until(lambda: len(h.injector.injected) == 2)
    assert h.recorder.start_count == 2


def test_hold_mode_push_to_talk(harness_factory: Any) -> None:
    h = harness_factory(mode="hold")
    h.listener.on_event(HotkeyEvent.TOGGLE)  # wrong-mode event is ignored
    time.sleep(0.05)
    assert h.recorder.start_count == 0

    h.listener.on_event(HotkeyEvent.HOLD_DOWN)
    assert wait_until(lambda: h.recorder.start_count == 1 and h.daemon.state is State.RECORDING)
    h.listener.on_event(HotkeyEvent.HOLD_UP)
    assert wait_until(lambda: len(h.injector.injected) == 1)
    assert h.daemon.state is State.IDLE
    assert h.feedback.events == ["start", "stop"]


def test_escape_cancels_recording_and_next_cycle_works(harness_factory: Any) -> None:
    h = harness_factory()
    toggle_start(h)
    h.listener.on_event(HotkeyEvent.CANCEL)

    assert wait_until(lambda: h.daemon.state is State.IDLE and h.recorder.abort_count == 1)
    assert h.recorder.stop_count == 0
    assert h.recorder.is_recording is False
    assert h.transcriber.calls == 0
    assert h.injector.injected == []
    assert h.feedback.events == ["start", "cancel"]

    toggle_start(h, expected_start=2)
    toggle_stop(h)
    assert wait_until(lambda: len(h.injector.injected) == 1)
    assert h.recorder.start_count == 2
    assert h.feedback.events == ["start", "cancel", "start", "stop"]


def test_hotkey_events_during_busy_states_are_ignored_without_deadlock(harness_factory: Any) -> None:
    gate = threading.Event()
    transcriber = FakeTranscriber(gate=gate)
    h = harness_factory(transcriber=transcriber)

    toggle_start(h)
    toggle_stop(h)
    assert transcriber.started.wait(2.0)
    assert h.daemon.state is State.TRANSCRIBING

    # These arrive while TRANSCRIBING and must be dropped.
    h.listener.on_event(HotkeyEvent.TOGGLE)
    h.listener.on_event(HotkeyEvent.CANCEL)
    h.listener.on_event(HotkeyEvent.HOLD_UP)
    gate.set()

    assert wait_until(lambda: len(h.injector.injected) == 1 and h.daemon.state is State.IDLE)
    time.sleep(0.08)
    assert h.recorder.start_count == 1
    assert h.injector.attempts == 1
    assert h.injector.injected == ["hello world "]
    assert h.transcriber.calls == 1


def test_silence_and_short_buffers_are_rejected_before_transcription(harness_factory: Any) -> None:
    silent = FakeRecorder(audio=np.zeros(16000, dtype=np.float32))
    h = harness_factory(recorder=silent)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: silent.stop_count == 1 and h.daemon.state is State.IDLE, timeout=3.0)
    assert h.transcriber.calls == 0
    assert h.injector.injected == []
    assert h.feedback.events == ["start", "stop"]

    short = FakeRecorder(audio=np.full(100, 0.5, dtype=np.float32))
    h2 = harness_factory(recorder=short)
    toggle_start(h2)
    toggle_stop(h2)
    assert wait_until(lambda: short.stop_count == 1 and h2.daemon.state is State.IDLE, timeout=3.0)
    assert h2.transcriber.calls == 0
    assert h2.injector.injected == []


def test_auto_stop_silence_finishes_recording(harness_factory: Any) -> None:
    recorder = FakeRecorder(auto_after_start=True)
    h = harness_factory(recorder=recorder)
    h.listener.on_event(HotkeyEvent.TOGGLE)
    assert wait_until(lambda: len(h.injector.injected) == 1 and h.daemon.state is State.IDLE)
    assert h.injector.injected == ["hello world "]
    assert h.recorder.stop_count == 1


def test_audio_start_failure_returns_to_idle_and_recovers(harness_factory: Any) -> None:
    recorder = FakeRecorder(start_errors=[AudioDeviceError("microphone unplugged"), None])
    h = harness_factory(recorder=recorder)

    h.listener.on_event(HotkeyEvent.TOGGLE)
    assert wait_until(
        lambda: recorder.start_count == 1
        and h.daemon.state is State.IDLE
        and recorder.stop_count == 0
    )
    assert h.injector.injected == []
    assert h.feedback.events == []

    toggle_start(h, expected_start=2)
    toggle_stop(h)
    assert wait_until(lambda: len(h.injector.injected) == 1)
    assert recorder.start_count == 2
    assert h.feedback.events == ["start", "stop"]


def test_audio_stop_failure_returns_to_idle(harness_factory: Any) -> None:
    recorder = FakeRecorder(stop_error=AudioDeviceError("unplugged during stop"))
    h = harness_factory(recorder=recorder)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: recorder.stop_count == 1 and h.daemon.state is State.IDLE, timeout=3.0)
    assert h.transcriber.calls == 0
    assert h.injector.injected == []


def test_transcription_failure_returns_to_idle(harness_factory: Any) -> None:
    transcriber = FakeTranscriber(error=TranscriptionError("model error"))
    h = harness_factory(transcriber=transcriber)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: transcriber.calls == 1 and h.daemon.state is State.IDLE, timeout=3.0)
    assert h.injector.attempts == 0
    assert h.injector.injected == []


def test_empty_transcript_is_not_injected(harness_factory: Any) -> None:
    transcriber = FakeTranscriber(text="  \n ")
    h = harness_factory(transcriber=transcriber)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: transcriber.calls == 1 and h.daemon.state is State.IDLE, timeout=3.0)
    assert h.injector.attempts == 0


def test_injection_failure_returns_to_idle(harness_factory: Any) -> None:
    injector = FakeInjector(error=RuntimeError("SendInput failed"))
    h = harness_factory(injector=injector)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: injector.attempts == 1 and h.daemon.state is State.IDLE, timeout=3.0)
    assert injector.injected == []

    # The daemon stays usable after an injection error.
    injector.error = None
    toggle_start(h, expected_start=2)
    toggle_stop(h)
    assert wait_until(lambda: len(injector.injected) == 1)
    assert h.daemon.state is State.IDLE


def test_sanitize_newlines_flag_is_forwarded_to_transcriber(harness_factory: Any) -> None:
    h = harness_factory(sanitize_newlines=False)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: len(h.injector.injected) == 1)
    assert h.transcriber.last_sanitize_newlines is False


def test_audio_is_resampled_to_16k_before_transcription(harness_factory: Any) -> None:
    # One second at 48 kHz must arrive at Whisper as 16,000 samples.
    recorder = FakeRecorder(audio=np.full(48000, 0.1, dtype=np.float32))
    h = harness_factory(recorder=recorder, sample_rate=48000)
    toggle_start(h)
    toggle_stop(h)
    assert wait_until(lambda: len(h.injector.injected) == 1)
    assert h.transcriber.last_audio is not None
    assert h.transcriber.last_audio.size == 16000


def test_transcript_is_not_logged_without_debug_flag(
    harness_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "top secret dictation words"
    h = harness_factory(transcriber=FakeTranscriber(text=secret))
    with caplog.at_level(logging.INFO, logger="localdictate.hotkey"):
        toggle_start(h)
        toggle_stop(h)
        assert wait_until(lambda: len(h.injector.injected) == 1)
    assert secret not in caplog.text
    assert "Transcribed" in caplog.text


def test_transcript_is_logged_with_debug_flag(
    harness_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "debug mode dictation words"
    h = harness_factory(
        transcriber=FakeTranscriber(text=secret),
        debug_transcripts=True,
    )
    with caplog.at_level(logging.INFO, logger="localdictate.hotkey"):
        toggle_start(h)
        toggle_stop(h)
        assert wait_until(lambda: len(h.injector.injected) == 1)
    assert secret in caplog.text


def test_stop_releases_all_resources_and_is_idempotent(harness_factory: Any) -> None:
    h = harness_factory()
    h.daemon.stop()
    assert h.listener.stopped is True
    assert h.recorder.close_count == 1
    assert h.injector.close_count == 1
    assert h.feedback.close_count == 1
    assert h.daemon.state is State.IDLE

    h.daemon.stop()
    assert h.daemon.state is State.IDLE


def test_listener_start_failure_propagates_and_leaves_daemon_startable() -> None:
    config = AppConfig()
    attempts = {"count": 0}

    class FlakyListener(FakeDaemonListener):
        def start(self) -> None:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise HotkeyError("no permission")
            super().start()

    daemon = DictationDaemon(
        config,
        FakeRecorder(),  # type: ignore[arg-type]
        FakeTranscriber(),  # type: ignore[arg-type]
        FakeInjector(),  # type: ignore[arg-type]
        listener_factory=lambda cfg, callback: FlakyListener(cfg, callback),
    )
    with pytest.raises(HotkeyError, match="no permission"):
        daemon.start()
    assert daemon.state is State.IDLE
    daemon.stop()

    daemon2 = DictationDaemon(
        config,
        FakeRecorder(),  # type: ignore[arg-type]
        FakeTranscriber(),  # type: ignore[arg-type]
        FakeInjector(),  # type: ignore[arg-type]
        listener_factory=lambda cfg, callback: FlakyListener(cfg, callback),
    )
    assert attempts["count"] == 1
    daemon2.start()
    try:
        assert FakeDaemonListener.last is not None and FakeDaemonListener.last.started is True
    finally:
        daemon2.stop()
