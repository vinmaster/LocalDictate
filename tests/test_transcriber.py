from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from localdictate.config import TranscriptionConfig
from localdictate.transcriber import (
    ModelNotAvailableError,
    Transcriber,
    TranscriptionError,
    download_model,
    enable_offline_environment,
    find_cached_model,
    sanitize_transcript,
)


class FakeModel:
    instances: list["FakeModel"] = []
    next_segments: list[str] = [" Hello world ", " second line"]
    next_error: Exception | None = None
    fail_warmup: bool = False
    init_error: Exception | None = None

    def __init__(self, model_size: str, **kwargs: Any) -> None:
        if FakeModel.init_error is not None:
            raise FakeModel.init_error
        self.model_size = model_size
        self.kwargs = kwargs
        self.calls: list[dict[str, Any]] = []
        self._warmed = False
        FakeModel.instances.append(self)

    def transcribe(self, audio: Any, **kwargs: Any) -> Any:
        self.calls.append({"audio": np.array(audio, copy=True), "kwargs": dict(kwargs)})
        is_warmup = (
            not self._warmed
            and kwargs.get("beam_size") == 1
            and kwargs.get("vad_filter") is False
            and len(audio) == 8000
        )
        if is_warmup:
            self._warmed = True
            if FakeModel.fail_warmup:
                raise RuntimeError("warmup failed")
            return iter([]), SimpleNamespace(language="en")
        self._warmed = True
        if FakeModel.next_error is not None:
            raise FakeModel.next_error
        return iter([SimpleNamespace(text=text) for text in FakeModel.next_segments]), SimpleNamespace(
            language="en"
        )


@pytest.fixture
def fake_whisper(monkeypatch: pytest.MonkeyPatch) -> type[FakeModel]:
    FakeModel.instances = []
    FakeModel.next_segments = [" Hello world ", " second line"]
    FakeModel.next_error = None
    FakeModel.fail_warmup = False
    FakeModel.init_error = None
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return FakeModel


def make_config(tmp_path: Path, **overrides: Any) -> TranscriptionConfig:
    values: dict[str, Any] = {
        "model_size": "base.en",
        "model_dir": tmp_path / "models",
        "device": "auto",
        "compute_type": "int8",
        "language": "en",
        "beam_size": 5,
        "vad_filter": True,
        "append_trailing_space": True,
    }
    values.update(overrides)
    return TranscriptionConfig(**values)


def test_offline_load_passes_local_files_only_and_warms_up(
    fake_whisper: type[FakeModel],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    config = make_config(tmp_path)
    transcriber = Transcriber(config, offline=True, warmup=True)
    assert transcriber.is_loaded is False
    transcriber.load()

    model = fake_whisper.instances[0]
    assert model.model_size == "base.en"
    assert model.kwargs == {
        "device": "auto",
        "compute_type": "int8",
        "download_root": str(config.model_dir),
        "local_files_only": True,
    }
    assert len(model.calls) == 1
    warm_audio = model.calls[0]["audio"]
    assert warm_audio.shape == (8000,)
    assert warm_audio.dtype == np.float32
    assert not np.any(warm_audio)
    assert model.calls[0]["kwargs"] == {
        "language": "en",
        "beam_size": 1,
        "vad_filter": False,
        "condition_on_previous_text": False,
    }
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"

    transcriber.load()
    assert len(fake_whisper.instances) == 1


def test_transcribe_uses_configured_options_and_sanitizes(
    fake_whisper: type[FakeModel],
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    transcriber = Transcriber(config, offline=True, warmup=True)
    transcriber.load()
    audio = np.full(16000, 0.2, dtype=np.float32)
    text = transcriber.transcribe(audio)

    assert text == "Hello world second line "
    model = fake_whisper.instances[0]
    call = model.calls[-1]
    assert np.array_equal(call["audio"], audio)
    assert call["kwargs"] == {
        "language": "en",
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": False,
    }


def test_transcribe_newline_policy_and_trailing_space(
    fake_whisper: type[FakeModel],
    tmp_path: Path,
) -> None:
    fake_whisper.next_segments = [" line one\nline two ", "tail"]
    config = make_config(tmp_path, append_trailing_space=False)
    transcriber = Transcriber(config, offline=True, warmup=True)
    transcriber.load()

    assert transcriber.transcribe(np.ones(1600, dtype=np.float32)) == "line one line two tail"
    assert (
        transcriber.transcribe(np.ones(1600, dtype=np.float32), sanitize_newlines=False)
        == "line one\nline two tail"
    )
    assert transcriber.transcribe(np.ones(1600, dtype=np.float32), sanitize_newlines=True) == (
        "line one line two tail"
    )


def test_language_auto_passes_none_but_warms_up_in_english(
    fake_whisper: type[FakeModel],
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, language="auto")
    transcriber = Transcriber(config, offline=True, warmup=True)
    transcriber.load()
    transcriber.transcribe(np.ones(1600, dtype=np.float32))

    model = fake_whisper.instances[0]
    assert model.calls[0]["kwargs"]["language"] == "en"
    assert model.calls[-1]["kwargs"]["language"] is None


def test_transcribe_lazily_loads_model(fake_whisper: type[FakeModel], tmp_path: Path) -> None:
    transcriber = Transcriber(make_config(tmp_path), offline=True, warmup=False)
    assert transcriber.is_loaded is False
    text = transcriber.transcribe(np.ones(1600, dtype=np.float32))
    assert text == "Hello world second line "
    assert transcriber.is_loaded is True
    # warmup disabled: the only call is the real transcription
    assert len(fake_whisper.instances[0].calls) == 1
    assert fake_whisper.instances[0].calls[0]["kwargs"]["beam_size"] == 5


def test_empty_audio_returns_empty_string(fake_whisper: type[FakeModel], tmp_path: Path) -> None:
    transcriber = Transcriber(make_config(tmp_path), offline=True, warmup=False)
    assert transcriber.transcribe(np.array([], dtype=np.float32)) == ""


def test_missing_offline_model_raises_actionable_error(
    fake_whisper: type[FakeModel],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_whisper.init_error = FileNotFoundError("not in cache")
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=fake_whisper))
    config = make_config(tmp_path)

    transcriber = Transcriber(config, offline=True, warmup=False)
    with pytest.raises(ModelNotAvailableError, match="download-model"):
        transcriber.load()
    assert transcriber.is_loaded is False

    online_ish = Transcriber(config, offline=False, warmup=False)
    with pytest.raises(TranscriptionError, match="Could not load") as caught:
        online_ish.load()
    assert not isinstance(caught.value, ModelNotAvailableError)


def test_online_model_load_passes_local_files_only_false(
    fake_whisper: type[FakeModel],
    tmp_path: Path,
) -> None:
    transcriber = Transcriber(make_config(tmp_path), offline=False, warmup=False)
    transcriber.load()
    assert fake_whisper.instances[0].kwargs["local_files_only"] is False


def test_warmup_failure_is_logged_but_not_fatal(
    fake_whisper: type[FakeModel],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_whisper.fail_warmup = True
    transcriber = Transcriber(make_config(tmp_path), offline=True, warmup=True)
    with caplog.at_level("WARNING"):
        transcriber.load()
    assert transcriber.is_loaded is True
    assert "warmup" in caplog.text.lower()
    assert transcriber.transcribe(np.ones(1600, dtype=np.float32)) == "Hello world second line "


def test_transcription_runtime_error_is_wrapped(
    fake_whisper: type[FakeModel],
    tmp_path: Path,
) -> None:
    transcriber = Transcriber(make_config(tmp_path), offline=True, warmup=True)
    transcriber.load()
    fake_whisper.next_error = RuntimeError("decode boom")
    with pytest.raises(TranscriptionError, match="decode boom"):
        transcriber.transcribe(np.ones(1600, dtype=np.float32))


def test_missing_faster_whisper_package_is_wrapped(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    transcriber = Transcriber(make_config(tmp_path), offline=True, warmup=False)
    with pytest.raises(TranscriptionError, match="could not be imported"):
        transcriber.load()


def test_sanitize_transcript_rules() -> None:
    assert sanitize_transcript("  Hello\n\nworld \r\n again  ") == "Hello world again "
    assert sanitize_transcript("Hello\nworld", append_trailing_space=False) == "Hello world"
    assert sanitize_transcript("Hello\nworld", sanitize_newlines=False) == "Hello\nworld "
    assert sanitize_transcript("Hello\nworld", sanitize_newlines=False, append_trailing_space=False) == (
        "Hello\nworld"
    )
    assert sanitize_transcript(" \n\t ") == ""
    assert sanitize_transcript("") == ""


def test_enable_offline_environment_sets_all_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(name, raising=False)
    enable_offline_environment()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["DO_NOT_TRACK"] == "1"


def _install_fake_fw_utils(
    monkeypatch: pytest.MonkeyPatch,
    download_impl: Any,
) -> types.ModuleType:
    package = types.ModuleType("faster_whisper")
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = download_impl  # type: ignore[attr-defined]
    package.utils = utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", package)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    return utils


def test_download_model_enables_network_and_uses_cache_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_download(size: str, **kwargs: Any) -> str:
        calls.append({"size": size, **kwargs})
        return str(Path(kwargs["cache_dir"]) / "snapshots" / "abc")

    _install_fake_fw_utils(monkeypatch, fake_download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = make_config(tmp_path)
    result = download_model(config)

    assert result == config.model_dir / "snapshots" / "abc"
    assert calls == [
        {"size": "base.en", "cache_dir": str(config.model_dir), "local_files_only": False}
    ]
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert config.model_dir.is_dir()


def test_download_model_returns_existing_local_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    local = tmp_path / "local-model"
    local.mkdir()
    config = make_config(tmp_path, model_dir=tmp_path / "cache", model_size=str(local))
    assert download_model(config) == local.resolve()
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_download_model_wraps_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_download(size: str, **kwargs: Any) -> str:
        raise OSError("network unavailable")

    _install_fake_fw_utils(monkeypatch, fail_download)
    with pytest.raises(TranscriptionError, match="network unavailable"):
        download_model(make_config(tmp_path))


def test_find_cached_model_is_offline_and_optional(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def cached_download(size: str, **kwargs: Any) -> str:
        calls.append({"size": size, **kwargs})
        return str(Path(kwargs["cache_dir"]) / "snapshot")

    _install_fake_fw_utils(monkeypatch, cached_download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    config = make_config(tmp_path)
    found = find_cached_model(config)

    assert found == config.model_dir / "snapshot"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert calls == [
        {"size": "base.en", "cache_dir": str(config.model_dir), "local_files_only": True}
    ]

    def missing_download(size: str, **kwargs: Any) -> str:
        raise FileNotFoundError("not cached")

    _install_fake_fw_utils(monkeypatch, missing_download)
    assert find_cached_model(config) is None


def test_find_cached_model_accepts_local_model_directory(tmp_path: Path) -> None:
    local = tmp_path / "local-model"
    local.mkdir()
    config = make_config(tmp_path, model_size=str(local))
    assert find_cached_model(config) == local.resolve()
