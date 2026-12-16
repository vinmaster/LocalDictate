from __future__ import annotations

from pathlib import Path

import pytest

import localdictate.config as config_module
from localdictate.config import (
    DEFAULT_CONFIG_TOML,
    ConfigError,
    load_config,
    parse_config_text,
    write_default_config,
)


def test_default_toml_is_valid_and_matches_spec() -> None:
    cfg = parse_config_text(DEFAULT_CONFIG_TOML)

    assert cfg.general.log_level == "INFO"
    assert cfg.general.audio_feedback is True
    assert cfg.hotkey.combination == "<ctrl>+<shift>+<space>"
    assert cfg.hotkey.mode == "toggle"
    assert cfg.hotkey.cancel_key == "<esc>"
    assert cfg.audio.device_index is None
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.max_recording_seconds == 120
    assert cfg.audio.silence_rms_threshold == 0.008
    assert cfg.audio.auto_stop_silence_seconds == 0.0
    assert cfg.transcription.model_size == "base.en"
    assert cfg.transcription.device == "auto"
    assert cfg.transcription.compute_type == "int8"
    assert cfg.transcription.language == "en"
    assert cfg.transcription.beam_size == 5
    assert cfg.transcription.vad_filter is True
    assert cfg.transcription.append_trailing_space is True
    assert cfg.injection.backend == "auto"
    assert cfg.injection.char_delay_ms == 2.0
    assert cfg.injection.chunk_size == 16
    assert cfg.injection.modifier_release_timeout_ms == 500
    assert cfg.injection.sanitize_newlines is True


def test_example_config_matches_generated_default() -> None:
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    assert example.read_text(encoding="utf-8").strip() == DEFAULT_CONFIG_TOML.strip()


def test_empty_config_uses_all_defaults() -> None:
    cfg = parse_config_text("")
    assert cfg.hotkey.combination == "<ctrl>+<shift>+<space>"
    assert cfg.audio.device_index is None


def test_partial_config_keeps_defaults_and_normalizes_values() -> None:
    cfg = parse_config_text(
        """
        [general]
        log_level = "debug"

        [hotkey]
        mode = "HOLD"

        [audio]
        device_index = 4
        """
    )
    assert cfg.general.log_level == "DEBUG"
    assert cfg.hotkey.mode == "hold"
    assert cfg.audio.device_index == 4
    assert cfg.injection.chunk_size == 16


def test_null_device_index_is_accepted() -> None:
    cfg = parse_config_text("[audio]\ndevice_index = null # system default\n")
    assert cfg.audio.device_index is None


def test_inline_null_inside_a_string_is_not_rewritten() -> None:
    cfg = parse_config_text('[hotkey]\ncombination = "null"\n')
    assert cfg.hotkey.combination == "null"


def test_model_dir_expands_user_home() -> None:
    cfg = parse_config_text('[transcription]\nmodel_dir = "~/localdictate-test-models"\n')
    assert cfg.transcription.model_dir == Path.home() / "localdictate-test-models"


def test_unknown_top_level_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="extra_forbidden|Extra inputs"):
        parse_config_text("[general]\nunknown = true\n")


def test_unknown_section_is_rejected() -> None:
    with pytest.raises(ConfigError, match="extra_forbidden|Extra inputs"):
        parse_config_text("[bogus]\nvalue = 1\n")


def test_invalid_enum_is_rejected() -> None:
    with pytest.raises(ConfigError, match="hotkey.mode"):
        parse_config_text('[hotkey]\nmode = "double-tap"\n')


def test_negative_delay_and_out_of_range_chunk_are_rejected() -> None:
    with pytest.raises(ConfigError, match="char_delay_ms"):
        parse_config_text("[injection]\nchar_delay_ms = -1\n")
    with pytest.raises(ConfigError, match="chunk_size"):
        parse_config_text("[injection]\nchunk_size = 0\n")
    with pytest.raises(ConfigError, match="chunk_size"):
        parse_config_text("[injection]\nchunk_size = 500\n")


def test_invalid_hotkey_strings_are_rejected() -> None:
    with pytest.raises(ConfigError, match="hotkey.combination"):
        parse_config_text('[hotkey]\ncombination = "<ctrl>++<space>"\n')
    with pytest.raises(ConfigError, match="duplicate"):
        parse_config_text('[hotkey]\ncombination = "<ctrl>+<CTRL>"\n')
    with pytest.raises(ConfigError, match="single key"):
        parse_config_text('[hotkey]\ncancel_key = "<esc>+a"\n')


def test_invalid_toml_is_rejected() -> None:
    with pytest.raises(ConfigError, match="Invalid TOML"):
        parse_config_text("[general\nlog_level = 'INFO'\n")


def test_explicit_config_load(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('[general]\nlog_level = "WARNING"\n', encoding="utf-8")
    cfg, loaded_path = load_config(path)
    assert cfg.general.log_level == "WARNING"
    assert loaded_path == path.resolve()


def test_missing_explicit_config_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_default_config_is_generated_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.toml"
    monkeypatch.setattr(config_module, "default_config_path", lambda: target)

    cfg, loaded_path = load_config()
    assert loaded_path == target.resolve()
    assert target.read_text(encoding="utf-8") == DEFAULT_CONFIG_TOML
    assert cfg.audio.device_index is None

    target.write_text('[general]\nlog_level = "ERROR"\n', encoding="utf-8")
    cfg2, _ = load_config()
    assert cfg2.general.log_level == "ERROR"
    assert target.read_text(encoding="utf-8") != DEFAULT_CONFIG_TOML


def test_write_default_config_does_not_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("existing", encoding="utf-8")
    assert write_default_config(path) == path
    assert path.read_text(encoding="utf-8") == "existing"
