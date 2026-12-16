from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import localdictate.audio as audio_module
import localdictate.cli as cli_module
import localdictate.hotkey as hotkey_module
import localdictate.injectors as injectors_module
import localdictate.transcriber as transcriber_module
from localdictate.audio import InputDeviceInfo
from localdictate.cli import TEST_INJECT_TEXT, build_parser, main
from localdictate.config import ConfigError


def write_config(tmp_path: Path, text: str = '[general]\nlog_level = "INFO"\n') -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_parser_accepts_config_before_or_after_subcommand() -> None:
    parser = build_parser()

    args = parser.parse_args([])
    assert args.command is None
    assert args.config is None
    assert args.debug_transcripts is False

    args = parser.parse_args(["--config", "before.toml", "run", "--debug-transcripts"])
    assert args.command == "run"
    assert args.config == "before.toml"
    assert args.debug_transcripts is True

    args = parser.parse_args(["run", "--config", "after.toml"])
    assert args.command == "run"
    assert args.config == "after.toml"
    assert args.debug_transcripts is False

    args = parser.parse_args(["run", "--config", "after.toml", "--debug-transcripts"])
    assert args.config == "after.toml"
    assert args.debug_transcripts is True

    args = parser.parse_args(["--config", "global.toml", "doctor"])
    assert args.command == "doctor"
    assert args.config == "global.toml"
    assert args.debug_transcripts is False


def test_parser_debug_flag_before_subcommand_is_preserved() -> None:
    parser = build_parser()
    args = parser.parse_args(["--debug-transcripts", "run"])
    assert args.debug_transcripts is True
    args = parser.parse_args(["--debug-transcripts", "run", "--config", "x.toml"])
    assert args.debug_transcripts is True
    assert args.config == "x.toml"


def test_no_subcommand_defaults_to_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config_path = write_config(tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(cli_module, "_cmd_run", lambda args: calls.append(args.command) or 0)
    # args.command is None when no subcommand was given; main maps it to run.
    assert main(["--config", str(config_path)]) == 0
    assert calls == [None]


def test_missing_config_returns_exit_code_2(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    missing = tmp_path / "missing.toml"
    code = main(["run", "--config", str(missing)])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "Configuration error" in captured.err
    assert str(missing) in captured.err


def test_invalid_config_returns_exit_code_2(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    config_path = write_config(tmp_path, "[injection]\nchunk_size = 0\n")
    code = main(["doctor", "--config", str(config_path)])
    captured = capsys.readouterr()
    assert code == 2
    assert "Invalid configuration" in captured.err
    assert "chunk_size" in captured.err


def test_list_devices_prints_indices_rates_and_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    devices = [
        InputDeviceInfo(1, "USB Microphone", 2, 44100.0, "MME", True),
        InputDeviceInfo(2, "Built-in Mic", 1, 48000.0, "WASAPI", False),
    ]
    monkeypatch.setattr(audio_module, "list_input_devices", lambda: devices)

    code = main(["--config", str(config_path), "list-devices"])
    out = capsys.readouterr().out
    assert code == 0
    assert "* [ 1] USB Microphone" in out
    assert "  [ 2] Built-in Mic" in out
    assert "48000 Hz" in out
    assert "WASAPI" in out
    assert "* = system default input device" in out


def test_list_devices_handles_audio_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    monkeypatch.setattr(
        audio_module,
        "list_input_devices",
        lambda: (_ for _ in ()).throw(audio_module.AudioError("PortAudio failed")),
    )
    code = main(["--config", str(config_path), "list-devices"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "PortAudio failed" in captured.err


class _FakeDoctorListener:
    backend_name = "dummy-listener"


class _FakeDoctorInjector:
    backend_name = "dummy-injector"

    def close(self) -> None:
        pass


def _patch_doctor_dependencies(monkeypatch: pytest.MonkeyPatch, model_path: Path | None) -> None:
    monkeypatch.setattr(cli_module, "_doctor_permissions", lambda report: None)
    monkeypatch.setattr(
        hotkey_module,
        "create_hotkey_listener",
        lambda config, callback: _FakeDoctorListener(),
    )
    monkeypatch.setattr(
        injectors_module,
        "create_injector",
        lambda config: _FakeDoctorInjector(),
    )
    monkeypatch.setattr(
        audio_module,
        "list_input_devices",
        lambda: [InputDeviceInfo(1, "USB Microphone", 2, 44100.0, "MME", True)],
    )
    monkeypatch.setattr(
        audio_module,
        "check_input_settings",
        lambda device, rate: (True, f"mono float32 capture supported at {rate} Hz"),
    )
    monkeypatch.setattr(
        transcriber_module,
        "find_cached_model",
        lambda config: model_path,
    )


def test_doctor_passes_when_all_checks_pass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    _patch_doctor_dependencies(monkeypatch, tmp_path / "models" / "snapshot")

    code = main(["--config", str(config_path), "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "[PASS] Global hotkey" in out
    assert "dummy-listener" in out
    assert "[PASS] Text injection backend" in out
    assert "dummy-injector" in out
    assert "[PASS] Microphone" in out
    assert "USB Microphone" in out
    assert "[PASS] Audio capture format" in out
    assert "16000 Hz" in out
    assert "[PASS] Offline model cache" in out
    assert "Result: all required checks passed" in out


def test_doctor_fails_when_model_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    _patch_doctor_dependencies(monkeypatch, None)

    code = main(["--config", str(config_path), "doctor"])
    out = capsys.readouterr().out
    assert code == 1
    assert "[FAIL] Offline model cache" in out
    assert "download-model" in out
    assert "Result: 1 failure(s)" in out


def test_doctor_reports_missing_configured_microphone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path, "[audio]\ndevice_index = 9\n")
    _patch_doctor_dependencies(monkeypatch, tmp_path / "models" / "snapshot")

    code = main(["--config", str(config_path), "doctor"])
    out = capsys.readouterr().out
    assert code == 1
    assert "[FAIL] Microphone" in out
    assert "device_index=9" in out
    assert "Available indices: 1" in out
    assert "[PASS] Offline model cache" in out


class _FakeTestInjector:
    def __init__(self) -> None:
        self.backend_name = "fake-backend"
        self.injected: list[str] = []
        self.provider: Any = "unset"
        self.close_count = 0
        self.error: Exception | None = None

    def set_modifier_state_provider(self, provider: Any) -> None:
        self.provider = provider

    def inject(self, text: str) -> None:
        if self.error is not None:
            raise self.error
        self.injected.append(text)

    def close(self) -> None:
        self.close_count += 1


def test_test_inject_waits_three_seconds_and_injects_sample(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    injector = _FakeTestInjector()
    sleeps: list[float] = []
    monkeypatch.setattr(injectors_module, "create_injector", lambda config: injector)
    monkeypatch.setattr(cli_module.time, "sleep", sleeps.append)

    code = main(["--config", str(config_path), "test-inject"])
    out = capsys.readouterr().out
    assert code == 0
    assert sleeps == [1.0, 1.0, 1.0]
    assert injector.provider is None
    assert injector.injected == [TEST_INJECT_TEXT]
    assert injector.injected[0] == "Hello World! — Café 123"
    assert injector.close_count == 1
    assert "fake-backend" in out
    assert "Focus the target window now" in out
    assert "Injected sample text" in out


def test_test_inject_reports_injection_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    injector = _FakeTestInjector()
    injector.error = injectors_module.InjectionError("SendInput blocked")
    monkeypatch.setattr(injectors_module, "create_injector", lambda config: injector)
    monkeypatch.setattr(cli_module.time, "sleep", lambda seconds: None)

    code = main(["--config", str(config_path), "test-inject"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Injection failed: SendInput blocked" in captured.err
    assert injector.close_count == 1


def test_test_inject_reports_backend_creation_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    monkeypatch.setattr(
        injectors_module,
        "create_injector",
        lambda config: (_ for _ in ()).throw(injectors_module.InjectionError("wtype not found")),
    )
    code = main(["--config", str(config_path), "test-inject"])
    captured = capsys.readouterr()
    assert code == 1
    assert "wtype not found" in captured.err


class _FakeRunInjector:
    def __init__(self) -> None:
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def test_run_fails_cleanly_when_offline_model_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    injector = _FakeRunInjector()

    class MissingModelTranscriber:
        def __init__(self, config: Any, *, offline: bool = True, warmup: bool = True) -> None:
            self.config = config
            self.offline = offline
            self.warmup = warmup

        def load(self) -> None:
            raise transcriber_module.ModelNotAvailableError(
                "offline model missing; run localdictate download-model"
            )

    monkeypatch.setattr(injectors_module, "create_injector", lambda config: injector)
    monkeypatch.setattr(transcriber_module, "Transcriber", MissingModelTranscriber)

    code = main(["--config", str(config_path), "run"])
    captured = capsys.readouterr()
    assert code == 1
    assert "offline model missing" in captured.err
    assert injector.close_count == 1


def test_run_holds_offline_env_and_never_imports_network_client_before_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import os

    config_path = write_config(tmp_path)
    observed: dict[str, str | None] = {}

    class ObservingTranscriber:
        def __init__(self, config: Any, *, offline: bool = True, warmup: bool = True) -> None:
            observed["HF_HUB_OFFLINE"] = os.environ.get("HF_HUB_OFFLINE")
            observed["TRANSFORMERS_OFFLINE"] = os.environ.get("TRANSFORMERS_OFFLINE")
            observed["HF_HUB_DISABLE_TELEMETRY"] = os.environ.get("HF_HUB_DISABLE_TELEMETRY")
            observed["offline"] = str(offline)

        def load(self) -> None:
            raise transcriber_module.ModelNotAvailableError("stop after env check")

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(injectors_module, "create_injector", lambda config: _FakeRunInjector())
    monkeypatch.setattr(transcriber_module, "Transcriber", ObservingTranscriber)

    code = main(["--config", str(config_path), "run"])
    assert code == 1
    assert observed == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "offline": "True",
    }
