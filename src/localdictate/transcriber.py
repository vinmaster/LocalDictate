"""Air-gapped faster-whisper wrapper with warmup and text sanitization."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import TranscriptionConfig
from .injectors.base import sanitize_newlines as _collapse_newlines

logger = logging.getLogger(__name__)

# Environment flags that keep Hugging Face libraries fully offline.
_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}

WARMUP_SECONDS = 0.5


class TranscriptionError(RuntimeError):
    """Raised when the local speech-to-text model cannot load or transcribe."""


class ModelNotAvailableError(TranscriptionError):
    """Raised when an offline model load cannot find a cached model."""


def enable_offline_environment() -> None:
    """Disable Hugging Face network access and telemetry for this process."""
    for name, value in _OFFLINE_ENV.items():
        os.environ[name] = value


def sanitize_transcript(
    text: str,
    *,
    sanitize_newlines: bool = True,
    append_trailing_space: bool = True,
) -> str:
    """Trim a transcript and, by default, turn line breaks into single spaces."""
    cleaned = text.strip()
    if sanitize_newlines:
        cleaned = _collapse_newlines(cleaned).strip()
    if append_trailing_space and cleaned:
        cleaned += " "
    return cleaned


class Transcriber:
    """Loads a faster-whisper model once and transcribes in-memory audio."""

    def __init__(
        self,
        config: TranscriptionConfig,
        *,
        offline: bool = True,
        warmup: bool = True,
    ) -> None:
        self.config = config
        self.offline = bool(offline)
        self.warmup_enabled = bool(warmup)
        self._model: Any | None = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load model weights from local storage and run the silent warmup."""
        with self._load_lock:
            if self._model is not None:
                return
            if self.offline:
                enable_offline_environment()
            try:
                from faster_whisper import WhisperModel
            except Exception as exc:
                raise TranscriptionError(
                    f"faster-whisper could not be imported: {exc}"
                ) from exc

            model_dir = Path(self.config.model_dir)
            try:
                model = WhisperModel(
                    self.config.model_size,
                    device=self.config.device,
                    compute_type=self.config.compute_type,
                    download_root=str(model_dir),
                    local_files_only=self.offline,
                )
            except Exception as exc:
                if self.offline:
                    raise ModelNotAvailableError(
                        f"Whisper model '{self.config.model_size}' is not available in the "
                        f"local cache at {model_dir}. Run 'localdictate download-model' "
                        "while online before using 'localdictate run' offline."
                    ) from exc
                raise TranscriptionError(
                    f"Could not load Whisper model '{self.config.model_size}': {exc}"
                ) from exc

            self._model = model
            logger.info(
                "Loaded Whisper model '%s' (device=%s, compute_type=%s)",
                self.config.model_size,
                self.config.device,
                self.config.compute_type,
            )
            if self.warmup_enabled:
                self._warmup()

    def _warmup(self) -> None:
        """Run a 0.5-second silent NumPy pass to remove first-use latency."""
        model = self._require_model()
        silence = np.zeros(int(16_000 * WARMUP_SECONDS), dtype=np.float32)
        language = "en" if self.config.language == "auto" else self.config.language
        started = time.perf_counter()
        try:
            segments, _info = model.transcribe(
                silence,
                language=language,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            for _segment in segments:
                pass
        except Exception as exc:
            logger.warning("Model warmup did not complete cleanly (%s); continuing", exc)
            return
        logger.info("Model warmup finished in %.2fs", time.perf_counter() - started)

    def transcribe(self, audio: np.ndarray, *, sanitize_newlines: bool = True) -> str:
        """Transcribe mono float32 audio at 16 kHz and return sanitized text."""
        if self._model is None:
            self.load()
        model = self._require_model()
        if audio is None or getattr(audio, "size", 0) == 0:
            return ""

        language = None if self.config.language == "auto" else self.config.language
        started = time.perf_counter()
        duration = float(audio.shape[0]) / 16_000.0
        try:
            segments, _info = model.transcribe(
                audio,
                language=language,
                beam_size=self.config.beam_size,
                vad_filter=self.config.vad_filter,
                condition_on_previous_text=False,
            )
            pieces: list[str] = []
            for segment in segments:
                segment_text = getattr(segment, "text", "") or ""
                segment_text = segment_text.strip()
                if segment_text:
                    pieces.append(segment_text)
        except Exception as exc:
            raise TranscriptionError(f"Local transcription failed: {exc}") from exc

        raw_text = " ".join(pieces)
        result = sanitize_transcript(
            raw_text,
            sanitize_newlines=sanitize_newlines,
            append_trailing_space=self.config.append_trailing_space,
        )
        elapsed = time.perf_counter() - started
        # Never log transcript content here; the daemon logs it only with the
        # explicit --debug-transcripts flag.
        logger.info(
            "Transcribed %.2fs of audio in %.2fs (%d characters)",
            duration,
            elapsed,
            len(result),
        )
        return result

    def _require_model(self) -> Any:
        if self._model is None:
            raise TranscriptionError("Whisper model is not loaded")
        return self._model


def download_model(
    config: TranscriptionConfig,
    *,
    model_size: str | None = None,
) -> Path:
    """Download and cache a Whisper model. This is the only network-using function."""
    size = (model_size or config.model_size).strip()
    candidate = Path(size).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    # The explicit download command must be able to reach the model hub even if
    # an offline flag was set in the parent environment.
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"

    try:
        from faster_whisper.utils import download_model as fw_download_model
    except Exception as exc:
        raise TranscriptionError(
            f"faster-whisper could not be imported: {exc}"
        ) from exc

    model_dir = Path(config.model_dir)
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        path = fw_download_model(
            size,
            cache_dir=str(model_dir),
            local_files_only=False,
        )
    except Exception as exc:
        raise TranscriptionError(f"Could not download model '{size}': {exc}") from exc
    return Path(path)


def find_cached_model(config: TranscriptionConfig) -> Path | None:
    """Return the local snapshot path for the configured model, or None if absent.

    This function never downloads and forces offline mode before importing any
    Hugging Face code.
    """
    size = config.model_size.strip()
    candidate = Path(size).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    enable_offline_environment()
    try:
        from faster_whisper.utils import download_model as fw_download_model

        path = fw_download_model(
            size,
            cache_dir=str(config.model_dir),
            local_files_only=True,
        )
        return Path(path)
    except Exception:
        return None
