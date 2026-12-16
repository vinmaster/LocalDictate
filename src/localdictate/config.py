"""Configuration loading and strict validation for LocalDictate."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

if sys.version_info >= (3, 11):  # pragma: no cover - version dependent
    import tomllib
else:  # pragma: no cover - version dependent
    import tomli as tomllib


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or is invalid."""


# TOML has no null literal, but the documented schema uses `device_index = null`.
# Bare null values are translated to this sentinel before TOML parsing and then
# converted back to None by the field validator.
_NULL_SENTINEL = "__LOCALDICTATE_NULL__"
_BARE_NULL_RE = re.compile(
    r"^(\s*[A-Za-z0-9_.-]+\s*=\s*)null(\s*(?:#.*)?)$",
    re.MULTILINE,
)


DEFAULT_CONFIG_TOML = """# LocalDictate configuration
# Precedence: CLI arguments -> --config PATH -> OS default path -> generated default.
# Linux/macOS default: ~/.config/localdictate/config.toml
# Windows default:     %APPDATA%\\LocalDictate\\config.toml

[general]
log_level = "INFO"                 # DEBUG, INFO, WARNING, ERROR
audio_feedback = true              # Play subtle start/stop chime

[hotkey]
combination = "<ctrl>+<shift>+<space>"
mode = "toggle"                    # "toggle" or "hold"
cancel_key = "<esc>"

[audio]
device_index = null                # null = system default input device
sample_rate = 16000
max_recording_seconds = 120
silence_rms_threshold = 0.008      # Minimum audio energy required to transcribe
auto_stop_silence_seconds = 0.0    # >0 automatically stops recording after N seconds of silence

[transcription]
model_dir = "~/.local/share/localdictate/models"
model_size = "base.en"             # tiny, base, small, medium, large-v3-turbo
device = "auto"                    # auto, cpu, cuda
compute_type = "int8"              # int8, float16, float32
language = "en"                    # ISO-639-1 code or "auto"
beam_size = 5
vad_filter = true                  # Strip non-speech segments via Silero VAD
append_trailing_space = true

[injection]
backend = "auto"                   # "auto", "win32_unicode", "macos_quartz", "pynput", "wtype", "ydotool"
char_delay_ms = 2.0                # Pacing between synthetic events/chunks to prevent dropped chars in Electron apps
chunk_size = 16                    # Characters per batch (used by macOS Quartz & Win32 SendInput batching)
modifier_release_timeout_ms = 500  # Wait for physical hotkey modifiers to clear before typing
sanitize_newlines = true           # Replace \\n with space to prevent accidental Enter/Submit in chat apps
"""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeneralConfig(_Section):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    audio_feedback: bool = True

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class HotkeyConfig(_Section):
    combination: str = "<ctrl>+<shift>+<space>"
    mode: Literal["toggle", "hold"] = "toggle"
    cancel_key: str = "<esc>"

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("combination")
    @classmethod
    def _validate_combination(cls, value: str) -> str:
        _validate_hotkey_string(value, "hotkey.combination")
        return value.strip()

    @field_validator("cancel_key")
    @classmethod
    def _validate_cancel_key(cls, value: str) -> str:
        _validate_hotkey_string(value, "hotkey.cancel_key", allow_combination=False)
        return value.strip()


def _validate_hotkey_string(value: str, field_name: str, *, allow_combination: bool = True) -> None:
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    tokens = [token.strip() for token in value.split("+")]
    if any(not token for token in tokens):
        raise ValueError(f"{field_name} contains an empty key token: {value!r}")
    if not allow_combination and len(tokens) != 1:
        raise ValueError(f"{field_name} must be a single key, for example '<esc>'")
    if len(set(token.lower() for token in tokens)) != len(tokens):
        raise ValueError(f"{field_name} contains duplicate keys: {value!r}")


class AudioConfig(_Section):
    device_index: int | None = Field(default=None, ge=0)
    sample_rate: int = Field(default=16000, ge=8000, le=192000)

    @field_validator("device_index", mode="before")
    @classmethod
    def _null_device_index(cls, value: Any) -> Any:
        if value == _NULL_SENTINEL:
            return None
        return value
    max_recording_seconds: float = Field(default=120.0, gt=0.0)
    silence_rms_threshold: float = Field(default=0.008, ge=0.0, le=1.0)
    auto_stop_silence_seconds: float = Field(default=0.0, ge=0.0)


class TranscriptionConfig(_Section):
    model_dir: Path = Path("~/.local/share/localdictate/models")
    model_size: str = "base.en"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: Literal["int8", "float16", "float32"] = "int8"
    language: str = "en"
    beam_size: int = Field(default=5, ge=1, le=20)
    vad_filter: bool = True
    append_trailing_space: bool = True

    @field_validator("model_dir", mode="before")
    @classmethod
    def _expand_model_dir(cls, value: Any) -> Any:
        if isinstance(value, (str, os.PathLike)):
            return _expand_path(value)
        return value

    @field_validator("model_size")
    @classmethod
    def _validate_model_size(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model_size must not be empty")
        return value

    @field_validator("language")
    @classmethod
    def _normalize_language(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("language must be an ISO-639-1 code or 'auto'")
        return "auto" if value.lower() == "auto" else value.lower()


class InjectionConfig(_Section):
    backend: Literal[
        "auto", "win32_unicode", "macos_quartz", "pynput", "wtype", "ydotool"
    ] = "auto"
    char_delay_ms: float = Field(default=2.0, ge=0.0, le=1000.0)
    chunk_size: int = Field(default=16, ge=1, le=64)
    modifier_release_timeout_ms: int = Field(default=500, ge=0, le=5000)
    sanitize_newlines: bool = True

    @field_validator("backend", mode="before")
    @classmethod
    def _normalize_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class AppConfig(_Section):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    hotkey: HotkeyConfig = Field(default_factory=HotkeyConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    injection: InjectionConfig = Field(default_factory=InjectionConfig)


def _expand_path(value: str | os.PathLike[str]) -> Path:
    expanded = os.path.expandvars(os.fspath(value))
    return Path(expanded).expanduser()


def default_config_dir() -> Path:
    """Return the OS-standard configuration directory for LocalDictate."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "LocalDictate"
    return Path.home() / ".config" / "localdictate"


def default_config_path() -> Path:
    """Return the OS-standard configuration file path."""
    return default_config_dir() / "config.toml"


def write_default_config(path: Path) -> Path:
    """Create a documented default config file if it does not exist."""
    path = Path(path).expanduser()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(DEFAULT_CONFIG_TOML)
    except FileExistsError:
        pass
    return path


def parse_config_text(text: str, *, source: str = "<config>") -> AppConfig:
    """Parse TOML text and validate it against the strict schema."""
    # Allow the documented `device_index = null` spelling even though TOML has
    # no null literal. The replacement is line-based and ignores quoted values.
    text = _BARE_NULL_RE.sub(lambda match: f'{match.group(1)}"{_NULL_SENTINEL}"{match.group(2)}', text)
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {source}: {exc}") from exc

    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        details = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
            details.append(f"{location}: {error.get('msg', 'invalid value')}")
        raise ConfigError(f"Invalid configuration in {source}: " + "; ".join(details)) from exc


def load_config(config_path: str | os.PathLike[str] | None = None) -> tuple[AppConfig, Path]:
    """Load configuration using the documented precedence.

    An explicit ``--config`` path must exist. When no explicit path is given,
    the OS-standard path is used, and a documented default file is generated
    there when it is missing.
    """
    if config_path is not None:
        path = Path(config_path).expanduser()
        if not path.exists():
            raise ConfigError(f"Configuration file not found: {path}")
        if not path.is_file():
            raise ConfigError(f"Configuration path is not a file: {path}")
    else:
        path = default_config_path()
        if not path.exists():
            path = write_default_config(path)

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file {path}: {exc}") from exc

    return parse_config_text(text, source=str(path)), path.resolve()
