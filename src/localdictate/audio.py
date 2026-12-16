"""Audio capture, silence filtering, and non-blocking feedback chimes."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .config import AudioConfig

logger = logging.getLogger(__name__)

MIN_AUDIO_SECONDS = 0.3
WHISPER_SAMPLE_RATE = 16_000

FeedbackEvent = Literal["start", "stop", "cancel"]


class AudioError(RuntimeError):
    """Base error for audio capture problems."""


class AudioDeviceError(AudioError):
    """Raised when PortAudio or an input device cannot be opened or fails."""


def _load_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except Exception as exc:  # PortAudio library missing, import error, etc.
        raise AudioError(
            f"sounddevice/PortAudio could not be loaded: {exc}. Install the PortAudio "
            "library for your OS and reinstall the 'sounddevice' package."
        ) from exc
    return sd


def rms_level(audio: np.ndarray) -> float:
    """Return the root-mean-square energy of a float audio buffer."""
    if audio.size == 0:
        return 0.0
    data = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(data))))


def validate_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: AudioConfig,
) -> tuple[bool, str]:
    """Reject empty, too-short, or near-silent buffers before transcription."""
    if audio.size == 0:
        return False, "recording is empty"
    duration = audio.size / float(sample_rate)
    if duration < MIN_AUDIO_SECONDS:
        return False, f"recording is shorter than {MIN_AUDIO_SECONDS:.1f}s ({duration:.3f}s)"
    rms = rms_level(audio)
    if rms < config.silence_rms_threshold:
        return False, (
            f"audio is below the silence threshold "
            f"(RMS {rms:.5f} < {config.silence_rms_threshold:.5f})"
        )
    return True, f"{duration:.2f}s, RMS {rms:.4f}"


def resample_to_whisper(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert mono float32 audio to the 16 kHz rate expected by Whisper."""
    samples = np.asarray(audio, dtype=np.float32)
    if sample_rate == WHISPER_SAMPLE_RATE or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    duration = samples.size / float(sample_rate)
    target_length = max(1, int(round(duration * WHISPER_SAMPLE_RATE)))
    old_times = np.linspace(0.0, duration, samples.size, endpoint=False, dtype=np.float64)
    new_times = np.linspace(0.0, duration, target_length, endpoint=False, dtype=np.float64)
    resampled = np.interp(new_times, old_times, samples.astype(np.float64))
    return np.ascontiguousarray(resampled, dtype=np.float32)


class AudioRecorder:
    """Thread-safe, in-memory microphone recorder for one dictation at a time."""

    def __init__(self, config: AudioConfig, *, sd_module: Any | None = None) -> None:
        self._config = config
        self._sd_module = sd_module
        self._sd: Any | None = None
        self._stream: Any | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._lock = threading.RLock()
        self._recording = False
        self._auto_stop = threading.Event()
        self._total_frames = 0
        self._silence_seconds = 0.0

    # -- Public API ---------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def auto_stop_requested(self) -> bool:
        """True when auto-stop silence or a stream failure ended the capture."""
        return self._auto_stop.is_set()

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def start(self) -> None:
        """Open the stream if needed and start recording into memory."""
        with self._lock:
            if self._recording:
                return
            sd = self._get_sounddevice()
            if self._stream is None:
                device = self._config.device_index
                device_label = "system default" if device is None else str(device)
                try:
                    self._stream = sd.InputStream(
                        samplerate=self._config.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=device,
                        callback=self._callback,
                    )
                except Exception as exc:
                    self._stream = None
                    raise AudioDeviceError(
                        f"Could not open input device ({device_label}): {exc}"
                    ) from exc

            self._queue = queue.Queue()
            self._auto_stop.clear()
            self._total_frames = 0
            self._silence_seconds = 0.0
            self._recording = True
            try:
                self._stream.start()
            except Exception as exc:
                self._recording = False
                self._invalidate_stream()
                raise AudioDeviceError(f"Could not start audio input: {exc}") from exc

            device = self._config.device_index
            logger.info(
                "Recording started (device=%s, rate=%d Hz)",
                "default" if device is None else device,
                self._config.sample_rate,
            )

    def stop(self) -> np.ndarray:
        """Stop recording and return the captured mono float32 samples."""
        with self._lock:
            stream = self._stream
            was_recording = self._recording
            self._recording = False
            failure: Exception | None = None
            if stream is not None:
                try:
                    stream.stop()
                except Exception as exc:  # PortAudioError on device removal, etc.
                    failure = exc
                    self._invalidate_stream()

            chunks = self._drain_queue()
            self._queue = queue.Queue()
            self._auto_stop.clear()
            if not was_recording and not chunks:
                return np.empty(0, dtype=np.float32)

            if failure is not None:
                logger.warning(
                    "Audio input device failed while stopping (%s); the next trigger "
                    "will open the active default device",
                    failure,
                )
                raise AudioDeviceError(f"Audio input device failed: {failure}") from failure

            if chunks:
                audio = np.concatenate(chunks).astype(np.float32, copy=False)
            else:
                audio = np.empty(0, dtype=np.float32)

            max_frames = int(round(self._config.max_recording_seconds * self._config.sample_rate))
            if audio.size > max_frames:
                logger.info(
                    "Recording reached the %.1fs limit; trimming the buffer",
                    self._config.max_recording_seconds,
                )
                audio = audio[:max_frames]

            duration = audio.size / float(self._config.sample_rate) if audio.size else 0.0
            logger.info("Recording stopped (%.2fs, %d samples)", duration, audio.size)
            return np.ascontiguousarray(audio, dtype=np.float32)

    def abort(self) -> None:
        """Discard the current recording immediately and return to a clean state."""
        with self._lock:
            self._recording = False
            stream = self._stream
            if stream is not None:
                try:
                    abort = getattr(stream, "abort", None)
                    if callable(abort):
                        abort()
                    else:  # pragma: no cover - fake/legacy streams
                        stream.stop()
                except Exception as exc:
                    logger.warning("Audio input abort failed (%s); reopening on next trigger", exc)
                    self._invalidate_stream()
            self._queue = queue.Queue()
            self._auto_stop.clear()
            self._total_frames = 0
            self._silence_seconds = 0.0
            logger.info("Recording cancelled")

    def close(self) -> None:
        """Stop and close the input stream."""
        with self._lock:
            self._recording = False
            self._invalidate_stream()
            self._queue = queue.Queue()
            self._auto_stop.clear()

    # -- Internals ----------------------------------------------------------

    def _get_sounddevice(self) -> Any:
        if self._sd_module is not None:
            return self._sd_module
        if self._sd is None:
            self._sd = _load_sounddevice()
        return self._sd

    def _invalidate_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            abort = getattr(stream, "abort", None)
            if callable(abort):
                abort()
            else:  # pragma: no cover - fake/legacy streams
                stop = getattr(stream, "stop", None)
                if callable(stop):
                    stop()
        except Exception:
            logger.debug("Ignoring error while aborting input stream", exc_info=True)
        try:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        except Exception:
            logger.debug("Ignoring error while closing input stream", exc_info=True)

    def _drain_queue(self) -> list[np.ndarray]:
        chunks: list[np.ndarray] = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                return chunks

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if not self._recording:
            return
        if status:
            logger.warning("Audio input status: %s", status)
        try:
            samples = np.asarray(indata, dtype=np.float32)
            if samples.ndim > 1:
                samples = samples[:, 0]
            chunk = np.nan_to_num(samples, copy=True).astype(np.float32, copy=False)
        except Exception:
            logger.debug("Could not convert an input audio callback block", exc_info=True)
            return

        frame_count = int(chunk.size)
        if frame_count == 0:
            return

        self._total_frames += frame_count
        auto_stop_seconds = self._config.auto_stop_silence_seconds
        if auto_stop_seconds > 0 and not self._auto_stop.is_set():
            if rms_level(chunk) < self._config.silence_rms_threshold:
                self._silence_seconds += frame_count / float(self._config.sample_rate)
            else:
                self._silence_seconds = 0.0
            if self._silence_seconds >= auto_stop_seconds:
                self._auto_stop.set()
        self._queue.put_nowait(chunk)


class AudioFeedback:
    """Non-blocking, synthesized sine-wave chimes played on a daemon thread."""

    SAMPLE_RATE = 24_000
    VOLUME = 0.12

    _NOTES: dict[str, tuple[tuple[float, float], ...]] = {
        "start": ((660.0, 0.085), (990.0, 0.095)),
        "stop": ((880.0, 0.075), (620.0, 0.100)),
        "cancel": ((420.0, 0.070), (300.0, 0.100)),
    }

    def __init__(self, *, enabled: bool = True, sd_module: Any | None = None) -> None:
        self.enabled = bool(enabled)
        self._sd_module = sd_module
        self._sd: Any | None = None
        self._tones: dict[str, np.ndarray] = {}
        self._queue: queue.Queue[str] = queue.Queue(maxsize=4)
        self._thread: threading.Thread | None = None
        self._thread_lock = threading.Lock()

    def play(self, event: FeedbackEvent) -> None:
        """Queue a chime without blocking the caller. Failures are debug-logged."""
        if not self.enabled:
            return
        self._ensure_thread()
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            logger.debug("Audio feedback queue is full; dropping %r chime", event)

    def close(self) -> None:
        """Stop the feedback worker without blocking."""
        self.enabled = False
        try:
            self._queue.put_nowait("")
        except queue.Full:
            pass

    def _ensure_thread(self) -> None:
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run,
                name="localdictate-audio-feedback",
                daemon=True,
            )
            self._thread.start()

    def _run(self) -> None:
        while self.enabled:
            try:
                event = self._queue.get()
            except Exception:  # pragma: no cover - defensive
                break
            if not event or not self.enabled:
                continue
            try:
                sd = self._sd_module
                if sd is None:
                    if self._sd is None:
                        self._sd = _load_sounddevice()
                    sd = self._sd
                tone = self._tones.get(event)
                if tone is None:
                    tone = self._build_tone(event)
                    self._tones[event] = tone
                sd.play(tone, samplerate=self.SAMPLE_RATE, blocking=False)
            except Exception as exc:
                # Audio feedback is optional; never let a missing output device
                # affect recording or injection.
                logger.debug("Audio feedback could not play %r chime: %s", event, exc)

    def _build_tone(self, event: str) -> np.ndarray:
        notes = self._NOTES.get(event)
        if notes is None:
            raise ValueError(f"Unknown feedback event: {event!r}")
        parts: list[np.ndarray] = []
        for frequency, duration in notes:
            count = max(1, int(self.SAMPLE_RATE * duration))
            times = np.arange(count, dtype=np.float32) / float(self.SAMPLE_RATE)
            wave = np.sin(2.0 * np.pi * frequency * times).astype(np.float32) * self.VOLUME
            fade_in = 0.006
            fade_out = 0.010
            envelope = np.minimum(
                1.0,
                np.minimum(times / fade_in, np.maximum(0.0, (duration - times) / fade_out)),
            )
            parts.append((wave * envelope.astype(np.float32)).astype(np.float32))
            parts.append(np.zeros(max(1, int(self.SAMPLE_RATE * 0.012)), dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)


def check_input_settings(device_index: int | None, sample_rate: int) -> tuple[bool, str]:
    """Check whether PortAudio can open an input at the requested format."""
    sd = _load_sounddevice()
    try:
        sd.check_input_settings(
            device=device_index,
            channels=1,
            dtype="float32",
            samplerate=sample_rate,
        )
        return True, f"mono float32 capture supported at {sample_rate} Hz"
    except Exception as exc:
        return False, str(exc)


@dataclass(frozen=True)
class InputDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    host_api: str
    is_default: bool


def list_input_devices() -> list[InputDeviceInfo]:
    """Return available PortAudio input devices and their sample rates."""
    sd = _load_sounddevice()
    try:
        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
        default_device = sd.default.device
    except Exception as exc:
        raise AudioError(f"Could not query PortAudio devices: {exc}") from exc

    default_index = -1
    try:
        if isinstance(default_device, int):
            default_index = default_device
        else:
            default_index = int(default_device[0])
    except (TypeError, IndexError, ValueError, KeyError):
        default_index = -1

    result: list[InputDeviceInfo] = []
    for index, info in enumerate(devices):
        try:
            max_channels = int(info.get("max_input_channels", 0))
        except Exception:
            continue
        if max_channels <= 0:
            continue
        host_index = int(info.get("hostapi", -1))
        host_name = "unknown"
        if 0 <= host_index < len(host_apis):
            host_name = str(host_apis[host_index].get("name", "unknown"))
        try:
            default_rate = float(info.get("default_samplerate", 0.0) or 0.0)
        except Exception:
            default_rate = 0.0
        result.append(
            InputDeviceInfo(
                index=index,
                name=str(info.get("name", "unknown")),
                max_input_channels=max_channels,
                default_samplerate=default_rate,
                host_api=host_name,
                is_default=(index == default_index),
            )
        )
    return result
