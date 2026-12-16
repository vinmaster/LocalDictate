"""Command-line interface for LocalDictate."""

from __future__ import annotations

import argparse
import glob
import logging
import os
import platform
import shutil
import sys
import time
from typing import Any

from . import __version__
from .config import AppConfig, ConfigError, load_config

logger = logging.getLogger(__name__)

TEST_INJECT_TEXT = "Hello World! — Café 123"

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localdictate",
        description=(
            "Offline, zero-clipboard, cross-platform dictation daemon. Speaks into "
            "the focused window using native Unicode input."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Path to config.toml (overrides the OS-standard config path)",
    )
    parser.add_argument(
        "--debug-transcripts",
        action="store_true",
        default=False,
        help="Write transcribed speech to the log (off by default)",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        metavar="{run,download-model,list-devices,doctor,test-inject}",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Start the background hotkey dictation daemon (default)",
        description="Start the background hotkey dictation daemon (default command).",
    )
    subparsers.add_parser(
        "download-model",
        help="Explicitly download/cache a Whisper model for offline use",
        description=(
            "Download the configured Whisper model into the local cache. "
            "This is the only command that uses the network."
        ),
    )
    subparsers.add_parser(
        "list-devices",
        help="List available PortAudio microphone indices and sample rates",
        description="List available PortAudio input devices and their sample rates.",
    )
    subparsers.add_parser(
        "doctor",
        help="Verify OS permissions, input backend, audio devices, and offline model cache",
        description=(
            "Check OS permissions, the configured injection and hotkey backends, "
            "microphone availability, and the local offline model cache."
        ),
    )
    subparsers.add_parser(
        "test-inject",
        help="Wait 3 seconds, then inject a sample Unicode test string",
        description=(
            "Wait 3 seconds, then inject a Unicode sample into the focused window "
            "to verify zero-clipboard text injection without using the microphone."
        ),
    )

    # Also accept the runtime options after the subcommand. SUPPRESS keeps a
    # value supplied before the subcommand from being overwritten by a default.
    for subparser in subparsers.choices.values():
        subparser.add_argument(
            "--config",
            metavar="PATH",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
        subparser.add_argument(
            "--debug-transcripts",
            action="store_true",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
    return parser


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _setup_logging(level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    # faster-whisper logs segment-level details at INFO. Keep it quieter than
    # LocalDictate's own logger, and never enable it below WARNING.
    logging.getLogger("faster_whisper").setLevel(max(numeric, logging.WARNING))
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _enable_offline_environment() -> None:
    for name, value in _OFFLINE_ENV.items():
        os.environ[name] = value


def _is_windows_admin() -> bool:
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _cmd_run(args: argparse.Namespace) -> int:
    config, config_path = load_config(args.config)
    _setup_logging(config.general.log_level)
    # Set offline variables before importing any Hugging Face/faster-whisper code.
    _enable_offline_environment()
    logger.info("LocalDictate %s starting (config: %s)", __version__, config_path)

    from .audio import AudioFeedback, AudioRecorder
    from .hotkey import DictationDaemon
    from .injectors import create_injector
    from .transcriber import ModelNotAvailableError, Transcriber, TranscriptionError

    try:
        injector = create_injector(config.injection)
    except Exception as exc:
        logger.error("Could not initialize text injection: %s", exc)
        return 1

    feedback = AudioFeedback(enabled=config.general.audio_feedback)
    recorder = AudioRecorder(config.audio)
    transcriber = Transcriber(config.transcription, offline=True, warmup=True)
    daemon = DictationDaemon(
        config,
        recorder,
        transcriber,
        injector,
        feedback=feedback,
        debug_transcripts=bool(getattr(args, "debug_transcripts", False)),
    )

    try:
        logger.info(
            "Loading local Whisper model '%s' from %s (offline mode)",
            config.transcription.model_size,
            config.transcription.model_dir,
        )
        transcriber.load()
        logger.info("Starting hotkey listener; press Ctrl+C to stop.")
        daemon.run_forever()
    except KeyboardInterrupt:
        logger.info("Interrupted; shutting down.")
    except (ModelNotAvailableError, TranscriptionError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.error("Dictation daemon could not start: %s", exc)
        return 1
    finally:
        daemon.stop()
    return 0


def _cmd_download_model(args: argparse.Namespace) -> int:
    config, _config_path = load_config(args.config)
    from .transcriber import TranscriptionError, download_model

    model_size = config.transcription.model_size
    model_dir = config.transcription.model_dir
    print(f"Downloading Whisper model '{model_size}' into {model_dir} ...", flush=True)
    try:
        cached_path = download_model(config.transcription)
    except TranscriptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Model cached at: {cached_path}")
    print("The model is ready for offline use with 'localdictate run'.")
    return 0


def _cmd_list_devices(args: argparse.Namespace) -> int:
    # Validate configuration even though this command does not need its values.
    load_config(args.config)
    from .audio import AudioError, list_input_devices

    try:
        devices = list_input_devices()
    except AudioError as exc:
        print(f"Audio error: {exc}", file=sys.stderr)
        return 1

    if not devices:
        print("No PortAudio input devices were found.")
        return 1

    print("Available PortAudio input devices:")
    for device in devices:
        marker = "*" if device.is_default else " "
        print(f"{marker} [{device.index:>2}] {device.name}")
        print(
            f"      input channels: {device.max_input_channels} | "
            f"default sample rate: {device.default_samplerate:.0f} Hz | "
            f"host API: {device.host_api}"
        )
    print("* = system default input device")
    return 0


def _cmd_test_inject(args: argparse.Namespace) -> int:
    config, _config_path = load_config(args.config)
    _setup_logging(config.general.log_level)
    from .injectors import create_injector

    try:
        injector = create_injector(config.injection)
    except Exception as exc:
        print(f"Could not initialize text injection: {exc}", file=sys.stderr)
        return 1

    try:
        print(f"Injection backend: {injector.backend_name}")
        print("Focus the target window now. Injecting in 3 seconds...", flush=True)
        for remaining in (3, 2, 1):
            print(f"{remaining}...", flush=True)
            time.sleep(1.0)
        injector.set_modifier_state_provider(None)
        injector.inject(TEST_INJECT_TEXT)
        print(f"\nInjected sample text: {TEST_INJECT_TEXT!r}", flush=True)
        return 0
    except Exception as exc:
        print(f"\nInjection failed: {exc}", file=sys.stderr)
        return 1
    finally:
        injector.close()


# ---------------------------------------------------------------------------
# Doctor
# ---------------------------------------------------------------------------


class _DoctorReport:
    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def passed(self, title: str, detail: str = "") -> None:
        print(f"[PASS] {title}: {detail}" if detail else f"[PASS] {title}")

    def info(self, title: str, detail: str = "") -> None:
        print(f"[INFO] {title}: {detail}" if detail else f"[INFO] {title}")

    def warn(self, title: str, detail: str = "") -> None:
        self.warnings += 1
        print(f"[WARN] {title}: {detail}" if detail else f"[WARN] {title}")

    def fail(self, title: str, detail: str = "") -> None:
        self.failures += 1
        print(f"[FAIL] {title}: {detail}" if detail else f"[FAIL] {title}")


def _doctor_permissions(report: _DoctorReport) -> None:
    """Check OS-specific permissions and display-server constraints."""
    if sys.platform == "win32":
        if _is_windows_admin():
            report.passed(
                "Windows integrity level",
                "process is elevated (Administrator); SendInput can reach normal and elevated windows",
            )
        else:
            report.info(
                "Windows integrity level",
                "not elevated; SendInput reaches normal apps. To type into elevated "
                "('Run as Administrator') windows, start LocalDictate from an "
                "Administrator terminal (Windows UIPI requires equal integrity levels).",
            )
        return

    if sys.platform == "darwin":
        from .injectors.macos import is_accessibility_trusted, quartz_available

        if quartz_available():
            report.passed("Quartz bindings", "pyobjc-framework-Quartz is available")
        else:
            report.warn(
                "Quartz bindings",
                "pyobjc-framework-Quartz is not installed; macOS injection will fall "
                "back to pynput. Install it with: pip install pyobjc-framework-Quartz",
            )
        if is_accessibility_trusted():
            report.passed(
                "macOS Accessibility permission",
                "process is trusted for global hotkeys and synthetic Unicode events",
            )
        else:
            report.fail(
                "macOS Accessibility permission",
                "not granted. Open System Settings -> Privacy & Security -> Accessibility "
                "and enable the app that runs LocalDictate (Terminal, iTerm, or the "
                "Python binary). Global hotkeys and text injection need this permission.",
            )
        report.info(
            "macOS Microphone permission",
            "grant access in System Settings -> Privacy & Security -> Microphone when "
            "prompted, then confirm that an input device appears below.",
        )
        return

    if sys.platform.startswith("linux"):
        from .injectors import desktop_environment, session_type

        session = session_type()
        desktop = desktop_environment() or "unknown"
        if session != "wayland":
            report.passed("Linux session", f"{session or 'unknown'} (desktop: {desktop})")
            return

        has_wtype = shutil.which("wtype") is not None
        has_ydotool = shutil.which("ydotool") is not None
        report.info(
            "Linux session",
            f"Wayland (desktop: {desktop}); wtype={'found' if has_wtype else 'missing'}, "
            f"ydotool={'found' if has_ydotool else 'missing'}",
        )
        if "gnome" in desktop:
            report.info(
                "Wayland compositor",
                "GNOME restricts the virtual-keyboard-unstable-v1 protocol used by wtype. "
                "Use ydotool (ydotoold + /dev/uinput) on GNOME Wayland.",
            )
            if has_ydotool:
                report.passed("Wayland injector tool", "ydotool is installed")
            elif has_wtype:
                report.warn(
                    "Wayland injector tool",
                    "only wtype is installed, but GNOME may reject it. Install ydotool and "
                    "start ydotoold for reliable injection on GNOME Wayland.",
                )
            else:
                report.fail(
                    "Wayland injector tool",
                    "neither wtype nor ydotool is installed. Install ydotool and start "
                    "ydotoold (recommended on GNOME), or install wtype on wlroots/KDE.",
                )
        else:
            if has_wtype:
                report.passed("Wayland injector tool", "wtype is installed")
            elif has_ydotool:
                report.passed(
                    "Wayland injector tool",
                    "ydotool is installed (wtype was not found)",
                )
            else:
                report.fail(
                    "Wayland injector tool",
                    "neither wtype nor ydotool is installed. Install wtype on "
                    "wlroots/Sway/Hyprland/KDE, or install ydotool and start ydotoold.",
                )

        readable = [path for path in glob.glob("/dev/input/event*") if os.access(path, os.R_OK)]
        if readable:
            report.passed(
                "Wayland hotkey input",
                f"{len(readable)} readable /dev/input/event* device(s); evdev can listen globally",
            )
        else:
            report.fail(
                "Wayland hotkey input",
                "no readable /dev/input/event* devices. Add your user to the 'input' "
                "group (for example: sudo usermod -aG input \"$USER\"), log out and back "
                "in, and make sure the 'evdev' Python package is installed.",
            )
        return

    report.info("OS permissions", f"no platform-specific checks for {sys.platform}")


def _doctor_hotkey(config: AppConfig, report: _DoctorReport) -> None:
    try:
        from .hotkey import create_hotkey_listener

        listener = create_hotkey_listener(config.hotkey, lambda _event: None)
        report.passed(
            "Global hotkey",
            f"{config.hotkey.combination} ({config.hotkey.mode}), cancel="
            f"{config.hotkey.cancel_key}; listener={listener.backend_name}",
        )
    except Exception as exc:
        report.fail("Global hotkey", str(exc))


def _doctor_injector(config: AppConfig, report: _DoctorReport) -> None:
    try:
        from .injectors import create_injector

        injector = create_injector(config.injection)
        try:
            report.passed(
                "Text injection backend",
                f"{injector.backend_name} (configured: {config.injection.backend})",
            )
        finally:
            injector.close()
    except Exception as exc:
        report.fail("Text injection backend", str(exc))


def _doctor_audio(config: AppConfig, report: _DoctorReport) -> None:
    from .audio import AudioError, check_input_settings, list_input_devices

    try:
        devices = list_input_devices()
    except Exception as exc:
        report.fail("Microphone devices", str(exc))
        return

    if not devices:
        report.fail(
            "Microphone devices",
            "PortAudio reported no input devices. Connect a microphone and check your "
            "OS audio settings.",
        )
        return

    default_device = next((device for device in devices if device.is_default), None)
    configured_index = config.audio.device_index
    selected = None

    if configured_index is not None:
        selected = next((device for device in devices if device.index == configured_index), None)
        if selected is None:
            available = ", ".join(str(device.index) for device in devices)
            report.fail(
                "Microphone",
                f"configured device_index={configured_index} was not found. Available "
                f"indices: {available}. Run 'localdictate list-devices' to choose one.",
            )
        else:
            report.passed(
                "Microphone",
                f"device {selected.index}: {selected.name} "
                f"(default sample rate {selected.default_samplerate:.0f} Hz, host API {selected.host_api})",
            )
    elif default_device is not None:
        selected = default_device
        report.passed(
            "Microphone",
            f"default device {default_device.index}: {default_device.name} "
            f"(default sample rate {default_device.default_samplerate:.0f} Hz, "
            f"host API {default_device.host_api})",
        )
    else:
        report.warn(
            "Microphone",
            "no system default input device is marked; PortAudio will use its own default.",
        )

    format_index = selected.index if selected is not None else None
    try:
        ok, detail = check_input_settings(format_index, config.audio.sample_rate)
    except Exception as exc:
        report.warn("Audio capture format", f"could not check settings: {exc}")
        return
    if ok:
        report.passed("Audio capture format", detail)
    else:
        report.warn(
            "Audio capture format",
            f"PortAudio could not confirm {config.audio.sample_rate} Hz mono float32 "
            f"capture ({detail}). Recording may still work if the device resamples; "
            "choose another device with 'localdictate list-devices' if needed.",
        )


def _doctor_model(config: AppConfig, report: _DoctorReport) -> None:
    try:
        from .transcriber import find_cached_model

        cached = find_cached_model(config.transcription)
    except Exception as exc:
        report.fail("Offline model cache", f"could not inspect cache: {exc}")
        return

    if cached is None:
        report.fail(
            "Offline model cache",
            f"model '{config.transcription.model_size}' is not cached under "
            f"{config.transcription.model_dir}. Run 'localdictate download-model' "
            "while online before using 'localdictate run' offline.",
        )
    else:
        report.passed(
            "Offline model cache",
            f"model '{config.transcription.model_size}' is available at {cached}",
        )


def _cmd_doctor(args: argparse.Namespace) -> int:
    config, config_path = load_config(args.config)
    report = _DoctorReport()

    print(f"LocalDictate doctor (version {__version__})")
    print(f"Config: {config_path}")
    print(
        f"Platform: {platform.system()} {platform.release()} | "
        f"Python {platform.python_version()} | {platform.machine()}"
    )
    if sys.platform.startswith("linux"):
        from .injectors import desktop_environment, session_type

        print(f"Session: {session_type()} | desktop: {desktop_environment() or 'unknown'}")
    print()

    _doctor_permissions(report)
    _doctor_hotkey(config, report)
    _doctor_injector(config, report)
    _doctor_audio(config, report)
    _doctor_model(config, report)

    print()
    if report.failures:
        print(
            f"Result: {report.failures} failure(s), {report.warnings} warning(s). "
            "Fix the FAIL items above before using LocalDictate."
        )
        return 1
    print(f"Result: all required checks passed ({report.warnings} warning(s)).")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "run"

    try:
        if command == "run":
            return _cmd_run(args)
        if command == "download-model":
            return _cmd_download_model(args)
        if command == "list-devices":
            return _cmd_list_devices(args)
        if command == "doctor":
            return _cmd_doctor(args)
        if command == "test-inject":
            return _cmd_test_inject(args)
        parser.error(f"Unknown command: {command}")
        return 2
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
