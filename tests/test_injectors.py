from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import localdictate.injectors as injectors_module
import localdictate.injectors.base as base_module
import localdictate.injectors.linux as linux_module
import localdictate.injectors.macos as macos_module
import localdictate.injectors.win32 as win32_module
from localdictate.config import InjectionConfig
from localdictate.injectors import (
    BaseInjector,
    InjectionError,
    chunk_text,
    chunk_text_utf16,
    create_injector,
    desktop_environment,
    sanitize_newlines,
    select_backend_name,
    session_type,
)


# ---------------------------------------------------------------------------
# Shared base helpers
# ---------------------------------------------------------------------------


class RecordingInjector(BaseInjector):
    backend_name = "recording"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.parts: list[str] = []
        self.enters = 0

    def _inject_text(self, text: str) -> None:
        self.parts.append(text)

    def _send_enter(self) -> None:
        self.enters += 1


def test_sanitize_newlines_collapses_runs_and_surrounding_space() -> None:
    assert sanitize_newlines("Hello\n\nworld\r\nagain\rnext") == "Hello world again next"
    assert sanitize_newlines("Hello \n world") == "Hello world"
    assert sanitize_newlines("no breaks") == "no breaks"


def test_sanitize_newlines_default_replaces_newlines_before_typing() -> None:
    injector = RecordingInjector(char_delay_ms=0)
    injector.inject("Hello\n\nworld\r\nagain\n")
    assert injector.parts == ["Hello world again "]
    assert injector.enters == 0


def test_newline_sanitization_can_be_disabled_for_explicit_enter_keys() -> None:
    injector = RecordingInjector(char_delay_ms=0, sanitize_newlines=False)
    injector.inject("a\nb\r\nc\rd")
    assert injector.parts == ["a", "b", "c", "d"]
    assert injector.enters == 3


def test_empty_text_does_not_call_backend() -> None:
    injector = RecordingInjector(char_delay_ms=0)
    injector.inject("")
    assert injector.parts == []
    assert injector.enters == 0


def test_inject_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        RecordingInjector().inject(None)  # type: ignore[arg-type]


def test_empty_lines_produce_consecutive_enter_keys() -> None:
    injector = RecordingInjector(char_delay_ms=0, sanitize_newlines=False)
    injector.inject("a\n\nb")
    assert injector.parts == ["a", "b"]
    assert injector.enters == 2


def test_pacing_between_segments_and_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(base_module.time, "sleep", sleeps.append)
    injector = RecordingInjector(char_delay_ms=2.5, sanitize_newlines=False)
    injector.inject("a\nb")
    assert sleeps == [0.0025, 0.0025]


def test_zero_delay_does_not_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(base_module.time, "sleep", sleeps.append)
    injector = RecordingInjector(char_delay_ms=0, sanitize_newlines=False)
    injector.inject("a\nb\nc")
    assert sleeps == []


def test_chunk_helpers() -> None:
    assert list(chunk_text("abcdefg", 3)) == ["abc", "def", "g"]
    assert list(chunk_text("abc", 10)) == ["abc"]
    assert list(chunk_text_utf16("a😀b", 2)) == ["a", "😀", "b"]
    assert list(chunk_text_utf16("😀😀", 3)) == ["😀", "😀"]
    assert list(chunk_text_utf16("a😀b", 1)) == ["a", "😀", "b"]
    assert list(chunk_text_utf16("abc", 2)) == ["ab", "c"]
    assert "".join(chunk_text_utf16("Café 😀 done", 4)) == "Café 😀 done"


def test_modifier_wait_polls_until_released(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(base_module.time, "sleep", sleeps.append)

    class ModInjector(RecordingInjector):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.checks = 0
            self.releases = 0

        def _physical_modifiers_pressed(self) -> bool:
            self.checks += 1
            return self.checks <= 2

        def _release_modifiers(self) -> None:
            self.releases += 1

    injector = ModInjector(char_delay_ms=0)
    injector.inject("x")
    # Initial check, two loop checks, then one final check after the loop.
    assert injector.checks == 4
    assert injector.releases == 0
    assert sleeps == [0.01]


def test_modifier_wait_sends_synthetic_release_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(base_module.time, "sleep", sleeps.append)

    class StuckInjector(RecordingInjector):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.releases = 0

        def _physical_modifiers_pressed(self) -> bool:
            return True

        def _release_modifiers(self) -> None:
            self.releases += 1

    injector = StuckInjector(char_delay_ms=0, modifier_release_timeout_ms=0)
    injector.inject("x")
    assert injector.releases == 1
    assert sleeps == [0.01]  # pause after synthetic release; no busy polling


def test_modifier_state_provider_is_used() -> None:
    injector = RecordingInjector(char_delay_ms=0, modifier_release_timeout_ms=0)
    held = {"value": True}
    injector.set_modifier_state_provider(lambda: held["value"])
    injector._physical_modifiers_pressed = lambda: False  # type: ignore[method-assign]
    injector._release_modifiers = lambda: held.__setitem__("value", False)  # type: ignore[method-assign]
    injector.inject("x")
    assert held["value"] is False


def test_physical_modifier_query_is_also_checked() -> None:
    injector = RecordingInjector(char_delay_ms=0, modifier_release_timeout_ms=0)
    calls: list[str] = []
    injector.set_modifier_state_provider(lambda: calls.append("provider") or False)
    injector._physical_modifiers_pressed = lambda: calls.append("physical") or True  # type: ignore[method-assign]
    injector._release_modifiers = lambda: calls.append("release")  # type: ignore[method-assign]
    injector.inject("x")
    assert calls == [
        "provider",
        "physical",
        "provider",
        "physical",
        "provider",
        "physical",
        "release",
    ]


# ---------------------------------------------------------------------------
# Windows SendInput backend
# ---------------------------------------------------------------------------


pytestmark_windows = pytest.mark.skipif(sys.platform != "win32", reason="win32 backend tests require Windows")


def _make_win32_injector(**kwargs: Any) -> Any:
    injector = win32_module.Win32UnicodeInjector(char_delay_ms=0, **kwargs)
    injector._physical_modifiers_pressed = lambda: False  # type: ignore[method-assign]
    injector._release_modifiers = lambda: None  # type: ignore[method-assign]
    return injector


@pytestmark_windows
def test_win32_input_struct_sizes() -> None:
    import ctypes

    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(win32_module._INPUT) == 40
        assert ctypes.sizeof(win32_module._KEYBDINPUT) == 24
    else:
        assert ctypes.sizeof(win32_module._INPUT) == 28
        assert ctypes.sizeof(win32_module._KEYBDINPUT) == 16


@pytestmark_windows
def test_win32_unicode_events_include_surrogate_pair_order(monkeypatch: pytest.MonkeyPatch) -> None:
    injector = _make_win32_injector()
    batches: list[list[Any]] = []
    monkeypatch.setattr(injector, "_send_inputs", batches.append)
    injector.inject("Aé😀")

    assert len(batches) == 1
    events = batches[0]
    assert [(event.ki.wScan, event.ki.dwFlags) for event in events] == [
        (0x41, 0x0004),
        (0x41, 0x0006),
        (0x00E9, 0x0004),
        (0x00E9, 0x0006),
        (0xD83D, 0x0004),  # high surrogate down
        (0xDE00, 0x0004),  # low surrogate down
        (0xD83D, 0x0006),  # high surrogate up
        (0xDE00, 0x0006),  # low surrogate up
    ]
    assert all(event.type == 1 for event in events)
    assert all(event.ki.wVk == 0 for event in events)


@pytestmark_windows
def test_win32_batches_are_clamped_to_32_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    injector = _make_win32_injector(chunk_size=64)
    batches: list[list[Any]] = []
    monkeypatch.setattr(injector, "_send_inputs", batches.append)
    injector.inject("x" * 40)
    assert [len(batch) // 2 for batch in batches] == [32, 8]


@pytestmark_windows
def test_win32_emoji_is_never_split_across_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    injector = _make_win32_injector(chunk_size=2)
    batches: list[list[Any]] = []
    monkeypatch.setattr(injector, "_send_inputs", batches.append)
    injector.inject("a😀b")
    # Chunks are "a", "😀", "b": 2, 4, and 2 INPUT events.
    assert [len(batch) for batch in batches] == [2, 4, 2]
    assert [(batch[0].ki.wScan, batch[1].ki.wScan) for batch in batches] == [
        (0x61, 0x61),
        (0xD83D, 0xDE00),
        (0x62, 0x62),
    ]


@pytestmark_windows
def test_win32_newline_disabled_sends_return_key(monkeypatch: pytest.MonkeyPatch) -> None:
    injector = _make_win32_injector(sanitize_newlines=False)
    batches: list[list[Any]] = []
    monkeypatch.setattr(injector, "_send_inputs", batches.append)
    injector.inject("a\nb")

    assert len(batches) == 3
    enter_events = batches[1]
    assert [(event.ki.wVk, event.ki.dwFlags) for event in enter_events] == [
        (0x0D, 0x0000),
        (0x0D, 0x0002),
    ]


@pytestmark_windows
def test_win32_sendinput_short_write_raises() -> None:
    injector = _make_win32_injector()

    class FailingUser32:
        @staticmethod
        def SendInput(count: int, array: Any, size: int) -> int:
            return 0

    injector._user32 = FailingUser32()
    with pytest.raises(InjectionError, match="SendInput injected 0"):
        injector.inject("hello")


@pytestmark_windows
def test_win32_release_modifiers_sends_keyups() -> None:
    injector = _make_win32_injector()
    batches: list[list[Any]] = []
    injector._send_inputs = batches.append  # type: ignore[method-assign]
    win32_module.Win32UnicodeInjector._release_modifiers(injector)
    vks = [event.ki.wVk for event in batches[0]]
    flags = [event.ki.dwFlags for event in batches[0]]
    assert vks == [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C]
    assert flags == [win32_module._KEYEVENTF_KEYUP] * len(vks)


@pytestmark_windows
def test_auto_injector_selects_win32() -> None:
    injector = create_injector(InjectionConfig())
    try:
        assert isinstance(injector, win32_module.Win32UnicodeInjector)
    finally:
        injector.close()


# ---------------------------------------------------------------------------
# macOS Quartz backend (tested with a fake Quartz module)
# ---------------------------------------------------------------------------


class _FakeQuartz:
    kCGEventSourceStateHIDSystemState = 1
    kCGHIDEventTap = 0

    def __init__(self) -> None:
        self.source = object()
        self.created: list[dict[str, Any]] = []
        self.posted: list[tuple[int, dict[str, Any]]] = []
        self.fail_unicode = False

    def CGEventSourceCreate(self, state: int) -> object:
        assert state == self.kCGEventSourceStateHIDSystemState
        return self.source

    def CGEventCreateKeyboardEvent(self, source: Any, keycode: int, is_down: bool) -> dict[str, Any]:
        event = {"source": source, "keycode": keycode, "down": is_down, "flags": None, "text": None, "n": 0}
        self.created.append(event)
        return event

    def CGEventKeyboardSetUnicodeString(self, event: dict[str, Any], count: int, string: str) -> None:
        if self.fail_unicode:
            raise TypeError("fake failure")
        event["text"] = string
        event["n"] = count

    def CGEventSetFlags(self, event: dict[str, Any], flags: int) -> None:
        event["flags"] = flags

    def CGEventPost(self, tap: int, event: dict[str, Any]) -> None:
        self.posted.append((tap, event))


@pytest.fixture
def fake_quartz(monkeypatch: pytest.MonkeyPatch) -> _FakeQuartz:
    fake = _FakeQuartz()
    monkeypatch.setitem(sys.modules, "Quartz", fake)
    monkeypatch.setattr(macos_module, "_IS_MACOS", True)
    monkeypatch.setattr(macos_module, "is_accessibility_trusted", lambda: True)
    return fake


def test_macos_chunks_unicode_and_posts_hid_events(fake_quartz: _FakeQuartz) -> None:
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0, chunk_size=5)
    text = "Hello 😀 world"
    injector.inject(text)

    texts = [event["text"] for _tap, event in fake_quartz.posted if event["down"]]
    assert len(texts) == len(list(chunk_text_utf16(text, 5)))
    assert "".join(texts) == text
    assert all(len(chunk.encode("utf-16-le")) // 2 <= 5 for chunk in texts)
    assert all(tap == fake_quartz.kCGHIDEventTap for tap, _event in fake_quartz.posted)
    assert all(event["flags"] == 0 for _tap, event in fake_quartz.posted)
    assert [event["down"] for _tap, event in fake_quartz.posted[:2]] == [True, False]
    assert fake_quartz.posted[0][1]["n"] == len(texts[0].encode("utf-16-le")) // 2


def test_macos_chunk_size_is_capped_at_20_utf16_units(fake_quartz: _FakeQuartz) -> None:
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0, chunk_size=64)
    injector.inject("a" * 55)
    texts = [event["text"] for _tap, event in fake_quartz.posted if event["down"]]
    assert [len(chunk) for chunk in texts] == [20, 20, 15]


def test_macos_emoji_chunk_is_not_split(fake_quartz: _FakeQuartz) -> None:
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0, chunk_size=2)
    injector.inject("a😀b")
    texts = [event["text"] for _tap, event in fake_quartz.posted if event["down"]]
    assert texts == ["a", "😀", "b"]
    emoji_events = [event for _tap, event in fake_quartz.posted if event["text"] == "😀"]
    assert all(event["n"] == 2 for event in emoji_events)


def test_macos_newline_disabled_posts_return_key(fake_quartz: _FakeQuartz) -> None:
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0, sanitize_newlines=False)
    injector.inject("a\nb")
    assert [event["keycode"] for _tap, event in fake_quartz.posted] == [0, 0, 36, 36, 0, 0]
    assert [event["down"] for _tap, event in fake_quartz.posted] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]


def test_macos_requires_accessibility_permission(monkeypatch: pytest.MonkeyPatch, fake_quartz: _FakeQuartz) -> None:
    monkeypatch.setattr(macos_module, "is_accessibility_trusted", lambda: False)
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0)
    with pytest.raises(InjectionError, match="Accessibility"):
        injector.inject("hello")
    assert fake_quartz.posted == []


def test_macos_release_modifiers_posts_keyups(fake_quartz: _FakeQuartz) -> None:
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0)
    injector._release_modifiers()
    assert [event["keycode"] for _tap, event in fake_quartz.posted] == [56, 60, 59, 62, 58, 61, 55, 54]
    assert all(event["down"] is False for _tap, event in fake_quartz.posted)
    assert all(event["flags"] == 0 for _tap, event in fake_quartz.posted)


def test_macos_physical_modifier_query(fake_quartz: _FakeQuartz) -> None:
    fake_quartz.CGEventSourceKeyState = lambda state, keycode: keycode == 56  # type: ignore[attr-defined]
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0)
    assert injector._physical_modifiers_pressed() is True
    fake_quartz.CGEventSourceKeyState = lambda state, keycode: False  # type: ignore[attr-defined]
    assert injector._physical_modifiers_pressed() is False


def test_macos_unicode_set_failure_raises(monkeypatch: pytest.MonkeyPatch, fake_quartz: _FakeQuartz) -> None:
    fake_quartz.fail_unicode = True
    injector = macos_module.MacOSQuartzInjector(char_delay_ms=0)
    with pytest.raises(InjectionError, match="CGEventKeyboardSetUnicodeString"):
        injector.inject("a")


# ---------------------------------------------------------------------------
# Linux backends (X11 pynput, Wayland wtype, ydotool)
# ---------------------------------------------------------------------------


class _FakePynputController:
    def __init__(self) -> None:
        self.typed: list[str] = []
        self.pressed: list[Any] = []
        self.released: list[Any] = []
        self.fail_on: str | None = None

    def type(self, char: str) -> None:
        if char == self.fail_on:
            raise RuntimeError("fake typing failure")
        self.typed.append(char)

    def press(self, key: Any) -> None:
        self.pressed.append(key)

    def release(self, key: Any) -> None:
        self.released.append(key)


class _FakeKey:
    enter = "ENTER"
    ctrl = "CTRL"
    ctrl_l = "CTRL_L"
    ctrl_r = "CTRL_R"
    shift = "SHIFT"
    shift_l = "SHIFT_L"
    shift_r = "SHIFT_R"
    alt = "ALT"
    alt_l = "ALT_L"
    alt_r = "ALT_R"
    alt_gr = "ALT_GR"
    cmd = "CMD"
    cmd_l = "CMD_L"
    cmd_r = "CMD_R"


def _make_pynput_injector(**kwargs: Any) -> tuple[Any, _FakePynputController, _FakeKey]:
    injector = object.__new__(linux_module.PynputInjector)
    BaseInjector.__init__(injector, char_delay_ms=0, **kwargs)
    controller = _FakePynputController()
    key = _FakeKey()
    injector._controller = controller
    injector._key = key
    injector._physical_modifiers_pressed = lambda: False  # type: ignore[method-assign]
    return injector, controller, key


def test_pynput_injector_types_unicode_char_by_char() -> None:
    injector, controller, _key = _make_pynput_injector()
    injector.inject("Café — 😀")
    assert "".join(controller.typed) == "Café — 😀"
    assert len(controller.typed) == len("Café — 😀")


def test_pynput_injector_newline_disabled_sends_enter() -> None:
    injector, controller, key = _make_pynput_injector(sanitize_newlines=False)
    injector.inject("a\nb")
    assert controller.typed == ["a", "b"]
    assert controller.pressed == [key.enter]
    assert controller.released == [key.enter]


def test_pynput_injector_wraps_controller_errors() -> None:
    injector, controller, _key = _make_pynput_injector()
    controller.fail_on = "b"
    with pytest.raises(InjectionError, match="index 1"):
        injector.inject("ab")


def test_pynput_release_modifiers_releases_all_variants() -> None:
    injector, controller, _key = _make_pynput_injector()
    injector._release_modifiers()
    assert controller.released == [
        "CTRL",
        "CTRL_L",
        "CTRL_R",
        "SHIFT",
        "SHIFT_L",
        "SHIFT_R",
        "ALT",
        "ALT_L",
        "ALT_R",
        "ALT_GR",
        "CMD",
        "CMD_L",
        "CMD_R",
    ]


class _FakeCompleted:
    def __init__(self, returncode: int = 0, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = b""


def _fake_subprocess_run(record: list[dict[str, Any]], *, returncode: int = 0, stderr: bytes = b""):
    def run(cmd: list[str], **kwargs: Any) -> _FakeCompleted:
        record.append({"cmd": cmd, **kwargs})
        return _FakeCompleted(returncode=returncode, stderr=stderr)

    return run


def test_wtype_injector_uses_stdin_and_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/wtype" if name == "wtype" else None)
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls))
    injector = linux_module.WtypeInjector(char_delay_ms=2.4)
    injector.inject("Café 😀")

    assert len(calls) == 1
    assert calls[0]["cmd"] == ["/usr/bin/wtype", "-d", "2", "-"]
    assert calls[0]["input"] == "Café 😀".encode("utf-8")
    assert calls[0]["check"] is False


def test_wtype_injector_newline_disabled_and_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/wtype")
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls))
    injector = linux_module.WtypeInjector(char_delay_ms=0, sanitize_newlines=False)
    injector.inject("a\nb")

    assert [call["cmd"] for call in calls] == [
        ["/usr/bin/wtype", "-"],
        ["/usr/bin/wtype", "-k", "Return"],
        ["/usr/bin/wtype", "-"],
    ]
    assert calls[0]["input"] == b"a"
    assert calls[2]["input"] == b"b"


def test_wtype_injector_reports_tool_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/wtype")
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls, returncode=1, stderr=b"no protocol"))
    injector = linux_module.WtypeInjector(char_delay_ms=0)
    with pytest.raises(InjectionError, match="no protocol"):
        injector.inject("x")


def test_wtype_injector_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: None)
    with pytest.raises(InjectionError, match="wtype"):
        linux_module.WtypeInjector()


def test_wtype_release_modifiers_command(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/wtype")
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls))
    injector = linux_module.WtypeInjector(char_delay_ms=0)
    injector._release_modifiers()
    assert calls[0]["cmd"] == [
        "/usr/bin/wtype",
        "-m",
        "ctrl",
        "-m",
        "shift",
        "-m",
        "alt",
        "-m",
        "logo",
    ]


def test_ydotool_injector_uses_type_with_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/ydotool" if name == "ydotool" else None)
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls))
    injector = linux_module.YdotoolInjector(char_delay_ms=3.0)
    injector.inject("Café")

    assert len(calls) == 1
    assert calls[0]["cmd"] == ["/usr/bin/ydotool", "type", "-d", "3", "-f", "-"]
    assert calls[0]["input"] == "Café".encode("utf-8")


def test_ydotool_enter_and_release_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/ydotool")
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls))
    injector = linux_module.YdotoolInjector(char_delay_ms=0, sanitize_newlines=False)
    injector.inject("a\nb")
    injector._release_modifiers()

    assert [call["cmd"] for call in calls[:3]] == [
        ["/usr/bin/ydotool", "type", "-d", "0", "-f", "-"],
        ["/usr/bin/ydotool", "key", "28:1", "28:0"],
        ["/usr/bin/ydotool", "type", "-d", "0", "-f", "-"],
    ]
    assert calls[3]["cmd"] == [
        "/usr/bin/ydotool",
        "key",
        "29:0",
        "97:0",
        "42:0",
        "54:0",
        "56:0",
        "100:0",
        "125:0",
        "126:0",
    ]


def test_ydotool_injector_reports_tool_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: "/usr/bin/ydotool")
    monkeypatch.setattr(linux_module.subprocess, "run", _fake_subprocess_run(calls, returncode=2, stderr=b"daemon down"))
    injector = linux_module.YdotoolInjector(char_delay_ms=0)
    with pytest.raises(InjectionError, match="daemon down"):
        injector.inject("x")


def test_ydotool_injector_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(linux_module.shutil, "which", lambda name: None)
    with pytest.raises(InjectionError, match="ydotool"):
        linux_module.YdotoolInjector()


def test_wayland_auto_prefers_ydotool_on_gnome(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(injectors_module.sys, "platform", "linux")
    monkeypatch.setattr(injectors_module, "session_type", lambda: "wayland")
    monkeypatch.setattr(injectors_module, "desktop_environment", lambda: "ubuntu:gnome")
    monkeypatch.setattr(injectors_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert select_backend_name(InjectionConfig()) == "ydotool"


def test_wayland_auto_prefers_wtype_on_wlroots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(injectors_module.sys, "platform", "linux")
    monkeypatch.setattr(injectors_module, "session_type", lambda: "wayland")
    monkeypatch.setattr(injectors_module, "desktop_environment", lambda: "sway")
    monkeypatch.setattr(injectors_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert select_backend_name(InjectionConfig()) == "wtype"


def test_wayland_auto_falls_back_or_reports_missing_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(injectors_module.sys, "platform", "linux")
    monkeypatch.setattr(injectors_module, "session_type", lambda: "wayland")
    monkeypatch.setattr(injectors_module, "desktop_environment", lambda: "sway")
    monkeypatch.setattr(injectors_module.shutil, "which", lambda name: "/usr/bin/ydotool" if name == "ydotool" else None)
    assert select_backend_name(InjectionConfig()) == "ydotool"

    monkeypatch.setattr(injectors_module.shutil, "which", lambda name: None)
    with pytest.raises(InjectionError, match="neither 'wtype' nor 'ydotool'"):
        select_backend_name(InjectionConfig())


def test_x11_auto_uses_pynput(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(injectors_module.sys, "platform", "linux")
    monkeypatch.setattr(injectors_module, "session_type", lambda: "x11")
    assert select_backend_name(InjectionConfig()) == "pynput"


def test_explicit_backend_rejected_on_wrong_os(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(injectors_module.sys, "platform", "win32")
    with pytest.raises(InjectionError, match="macOS"):
        select_backend_name(InjectionConfig(backend="macos_quartz"))
    with pytest.raises(InjectionError, match="Linux"):
        select_backend_name(InjectionConfig(backend="wtype"))
