from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import localdictate.audio as audio_module
from localdictate.audio import (
    AudioConfig,
    AudioDeviceError,
    AudioError,
    AudioFeedback,
    AudioRecorder,
    check_input_settings,
    list_input_devices,
    resample_to_whisper,
    rms_level,
    validate_audio,
)


class FakeStream:
    def __init__(self, options: dict[str, Any], *, fail_start: bool = False) -> None:
        self.options = options
        self.fail_start = fail_start
        self.fail_stop = False
        self.started = False
        self.stopped = False
        self.aborted = False
        self.closed = False

    def start(self) -> None:
        if self.fail_start:
            raise RuntimeError("fake start failure")
        self.started = True

    def stop(self) -> None:
        if self.fail_stop:
            raise RuntimeError("fake device unplugged")
        self.stopped = True
        self.started = False

    def abort(self) -> None:
        self.aborted = True
        self.started = False

    def close(self) -> None:
        self.closed = True

    def push(self, samples: Any, *, status: Any = None) -> None:
        array = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        self.options["callback"](array, len(array), None, status)


class FakeSD:
    def __init__(self) -> None:
        self.streams: list[FakeStream] = []
        self.fail_next_start = False
        self.play_calls: list[dict[str, Any]] = []
        self.play_error: Exception | None = None
        self.checked: list[dict[str, Any]] = []

    def InputStream(self, **kwargs: Any) -> FakeStream:
        stream = FakeStream(kwargs, fail_start=self.fail_next_start)
        self.fail_next_start = False
        self.streams.append(stream)
        return stream

    def play(self, data: Any, *, samplerate: int, blocking: bool) -> None:
        if self.play_error is not None:
            raise self.play_error
        self.play_calls.append({"data": data, "samplerate": samplerate, "blocking": blocking})

    def check_input_settings(self, **kwargs: Any) -> None:
        self.checked.append(kwargs)


def make_config(**overrides: Any) -> AudioConfig:
    values: dict[str, Any] = {
        "device_index": None,
        "sample_rate": 16000,
        "max_recording_seconds": 120.0,
        "silence_rms_threshold": 0.01,
        "auto_stop_silence_seconds": 0.0,
    }
    values.update(overrides)
    return AudioConfig(**values)


def wait_until(predicate: Any, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_start_opens_stream_with_expected_format_and_stop_concatenates() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(), sd_module=sd)
    recorder.start()
    assert recorder.is_recording is True
    assert len(sd.streams) == 1
    stream = sd.streams[0]
    assert stream.options["samplerate"] == 16000
    assert stream.options["channels"] == 1
    assert stream.options["dtype"] == "float32"
    assert stream.options["device"] is None

    stream.push([0.1, 0.2, 0.3])
    stream.push([0.4, 0.5])
    audio = recorder.stop()

    assert recorder.is_recording is False
    np.testing.assert_allclose(audio, np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32))
    assert audio.dtype == np.float32
    assert stream.stopped is True


def test_second_recording_reuses_stream_and_does_not_leak_old_samples() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(), sd_module=sd)
    recorder.start()
    sd.streams[0].push([0.9, 0.8])
    recorder.stop()

    recorder.start()
    assert len(sd.streams) == 1
    sd.streams[0].push([0.1, 0.2])
    audio = recorder.stop()
    np.testing.assert_allclose(audio, np.array([0.1, 0.2], dtype=np.float32))


def test_configured_device_index_is_passed() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(device_index=7), sd_module=sd)
    recorder.start()
    assert sd.streams[0].options["device"] == 7
    recorder.stop()


def test_max_recording_seconds_trims_buffer() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(max_recording_seconds=0.001), sd_module=sd)
    recorder.start()
    sd.streams[0].push(np.arange(32, dtype=np.float32))
    audio = recorder.stop()
    assert audio.size == 16
    np.testing.assert_allclose(audio, np.arange(16, dtype=np.float32))


def test_auto_stop_triggers_after_configured_silence() -> None:
    sd = FakeSD()
    config = make_config(auto_stop_silence_seconds=0.001, silence_rms_threshold=0.01)
    recorder = AudioRecorder(config, sd_module=sd)
    recorder.start()
    stream = sd.streams[0]
    stream.push(np.zeros(8, dtype=np.float32))  # 0.5 ms silence
    assert recorder.auto_stop_requested is False
    stream.push(np.ones(8, dtype=np.float32) * 0.5)  # speech resets silence
    assert recorder.auto_stop_requested is False
    stream.push(np.zeros(8, dtype=np.float32))  # 0.5 ms silence
    assert recorder.auto_stop_requested is False
    stream.push(np.zeros(8, dtype=np.float32))  # 1.0 ms total silence
    assert recorder.auto_stop_requested is True

    recorder.stop()
    assert recorder.auto_stop_requested is False


def test_auto_stop_disabled_by_default() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(auto_stop_silence_seconds=0.0), sd_module=sd)
    recorder.start()
    sd.streams[0].push(np.zeros(16000, dtype=np.float32))
    assert recorder.auto_stop_requested is False
    recorder.stop()


def test_abort_clears_buffer_and_next_recording_is_clean() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(), sd_module=sd)
    recorder.start()
    stream = sd.streams[0]
    stream.push([0.5, 0.6, 0.7])
    recorder.abort()
    assert recorder.is_recording is False
    assert stream.aborted is True
    assert recorder.total_frames == 0

    recorder.start()
    assert sd.streams[-1] is stream
    stream.push([0.1])
    audio = recorder.stop()
    np.testing.assert_allclose(audio, np.array([0.1], dtype=np.float32))


def test_stop_failure_reopens_active_default_device_on_next_trigger() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(), sd_module=sd)
    recorder.start()
    first = sd.streams[0]
    first.fail_stop = True
    first.push([0.2, 0.3])
    with pytest.raises(AudioDeviceError, match="fake device unplugged"):
        recorder.stop()
    assert first.closed is True
    assert recorder.is_recording is False

    recorder.start()
    assert len(sd.streams) == 2
    second = sd.streams[1]
    second.push([0.4, 0.5])
    audio = recorder.stop()
    np.testing.assert_allclose(audio, np.array([0.4, 0.5], dtype=np.float32))


def test_start_failure_discards_stream_and_recovers() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(), sd_module=sd)
    sd.fail_next_start = True
    with pytest.raises(AudioDeviceError, match="fake start failure"):
        recorder.start()
    assert recorder.is_recording is False
    assert sd.streams[0].closed is True

    recorder.start()
    assert len(sd.streams) == 2
    sd.streams[1].push([0.7])
    np.testing.assert_allclose(recorder.stop(), np.array([0.7], dtype=np.float32))


def test_sounddevice_import_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_import() -> Any:
        raise AudioError("sounddevice/PortAudio could not be loaded: missing")

    monkeypatch.setattr(audio_module, "_load_sounddevice", fail_import)
    recorder = AudioRecorder(make_config())
    with pytest.raises(AudioError, match="PortAudio"):
        recorder.start()


def test_zero_frames_and_nan_input_are_safe() -> None:
    sd = FakeSD()
    recorder = AudioRecorder(make_config(), sd_module=sd)
    recorder.start()
    stream = sd.streams[0]
    stream.options["callback"](np.zeros((0, 1), dtype=np.float32), 0, None, None)
    array = np.array([[0.2], [np.nan], [0.4]], dtype=np.float32)
    stream.options["callback"](array, 3, None, "input overflow")
    audio = recorder.stop()
    np.testing.assert_allclose(audio, np.array([0.2, 0.0, 0.4], dtype=np.float32))


def test_rms_and_validation_rules() -> None:
    config = make_config()
    assert rms_level(np.zeros(10, dtype=np.float32)) == 0.0
    assert rms_level(np.array([0.5, -0.5], dtype=np.float32)) == pytest.approx(0.5)

    ok, reason = validate_audio(np.array([], dtype=np.float32), 16000, config)
    assert ok is False and "empty" in reason

    ok, reason = validate_audio(np.ones(100, dtype=np.float32) * 0.5, 16000, config)
    assert ok is False and "shorter" in reason

    ok, reason = validate_audio(np.zeros(16000, dtype=np.float32), 16000, config)
    assert ok is False and "threshold" in reason

    ok, reason = validate_audio(np.ones(4800, dtype=np.float32) * 0.1, 16000, config)
    assert ok is True and "0.30s" in reason

    ok, _ = validate_audio(np.full(16000, 0.2, dtype=np.float32), 8000, config)
    assert ok is True


def test_resample_to_whisper_preserves_constant_and_length() -> None:
    same = np.linspace(0.0, 1.0, 160, dtype=np.float32)
    returned = resample_to_whisper(same, 16000)
    np.testing.assert_allclose(returned, same)
    assert returned.dtype == np.float32

    forty_eight_k = np.full(4800, 0.25, dtype=np.float32)
    converted = resample_to_whisper(forty_eight_k, 48000)
    assert converted.size == 1600
    np.testing.assert_allclose(converted, 0.25, atol=1e-6)
    assert converted.dtype == np.float32

    assert resample_to_whisper(np.array([], dtype=np.float32), 44100).size == 0
    assert resample_to_whisper(np.array([0.5], dtype=np.float32), 32000).size == 1


def test_audio_feedback_plays_cached_tones_off_the_calling_thread() -> None:
    sd = FakeSD()
    feedback = AudioFeedback(enabled=True, sd_module=sd)
    try:
        feedback.play("start")
        assert wait_until(lambda: len(sd.play_calls) == 1)
        feedback.play("stop")
        feedback.play("cancel")
        assert wait_until(lambda: len(sd.play_calls) == 3)
        assert [call["samplerate"] for call in sd.play_calls] == [24000, 24000, 24000]
        assert all(call["blocking"] is False for call in sd.play_calls)
        start_tone = sd.play_calls[0]["data"]
        assert start_tone.dtype == np.float32
        assert start_tone.size == int(24000 * (0.085 + 0.012 + 0.095 + 0.012))
        assert float(np.max(np.abs(start_tone))) <= AudioFeedback.VOLUME + 1e-5

        # A second start reuses the cached tone rather than rebuilding it.
        feedback.play("start")
        assert wait_until(lambda: len(sd.play_calls) == 4)
        assert sd.play_calls[3]["data"] is start_tone
    finally:
        feedback.close()
        if feedback._thread is not None:
            feedback._thread.join(timeout=1.0)


def test_audio_feedback_disabled_does_nothing() -> None:
    sd = FakeSD()
    feedback = AudioFeedback(enabled=False, sd_module=sd)
    feedback.play("start")
    assert feedback._thread is None
    assert sd.play_calls == []


def test_audio_feedback_failure_is_swallowed() -> None:
    sd = FakeSD()
    sd.play_error = RuntimeError("no output device")
    feedback = AudioFeedback(enabled=True, sd_module=sd)
    try:
        feedback.play("start")
        assert wait_until(lambda: not feedback._queue.empty() or (feedback._thread is not None and feedback._thread.is_alive()))
        feedback.play("cancel")
        # The worker must survive a playback error and process the next chime.
        sd.play_error = None
        feedback.play("stop")
        assert wait_until(lambda: len(sd.play_calls) >= 1)
        assert sd.play_calls[-1]["data"] is not None
    finally:
        feedback.close()
        if feedback._thread is not None:
            feedback._thread.join(timeout=1.0)


def test_feedback_rejects_unknown_event() -> None:
    feedback = AudioFeedback(enabled=True, sd_module=FakeSD())
    with pytest.raises(ValueError, match="Unknown feedback event"):
        feedback._build_tone("bogus")


def test_list_input_devices_filters_and_marks_default(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sd = SimpleNamespace(
        query_devices=lambda: [
            {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000.0, "hostapi": 0},
            {"name": "USB Mic", "max_input_channels": 2, "default_samplerate": 44100.0, "hostapi": 0},
            {"name": "Laptop Mic", "max_input_channels": 1, "default_samplerate": 48000.0, "hostapi": 1},
        ],
        query_hostapis=lambda: [{"name": "MME"}, {"name": "WASAPI"}],
        default=SimpleNamespace(device=(1, 0)),
    )
    monkeypatch.setattr(audio_module, "_load_sounddevice", lambda: fake_sd)

    devices = list_input_devices()
    assert [device.index for device in devices] == [1, 2]
    assert [device.name for device in devices] == ["USB Mic", "Laptop Mic"]
    assert [device.is_default for device in devices] == [True, False]
    assert devices[0].max_input_channels == 2
    assert devices[0].default_samplerate == 44100.0
    assert devices[0].host_api == "MME"
    assert devices[1].host_api == "WASAPI"


def test_check_input_settings_passes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sd = FakeSD()
    monkeypatch.setattr(audio_module, "_load_sounddevice", lambda: fake_sd)
    ok, detail = check_input_settings(3, 16000)
    assert ok is True
    assert "16000" in detail
    assert fake_sd.checked == [
        {"device": 3, "channels": 1, "dtype": "float32", "samplerate": 16000}
    ]
