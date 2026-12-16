# LocalDictate

LocalDictate is an offline, zero-clipboard CLI dictation daemon. Press a global hotkey, speak, and LocalDictate types the transcript into the focused window with native Unicode input.

- **Offline:** `localdictate run` uses a cached faster-whisper model with network access disabled.
- **Zero clipboard:** text is injected directly with OS input APIs. LocalDictate never reads, clears, writes, or restores the clipboard.
- **Focus preserving:** the target window keeps focus and receives text without a paste shortcut.
- **Cross-platform:** Windows 10/11, macOS 13+, Linux X11, and Linux Wayland.

## Requirements and platform support

- Python 3.10 or newer.
- A working microphone and PortAudio. On Debian/Ubuntu Linux, install `libportaudio2`.
- About 1 GB of free disk space for the default `base.en` model and Python dependencies.

| Platform | Global hotkey | Text injection | Notes |
| --- | --- | --- | --- |
| Windows 10/11 | `pynput` | `win32_unicode` (`SendInput` + `KEYEVENTF_UNICODE`) | UIPI blocks typing into elevated windows unless LocalDictate runs at the same integrity level (Administrator). |
| macOS 13+ | `pynput` | `macos_quartz` (`CGEventKeyboardSetUnicodeString`), with `pynput` fallback | Grant Accessibility and Microphone permissions in System Settings -> Privacy & Security. `pyobjc-framework-Quartz` is installed by default on macOS. |
| Linux X11 | `pynput` | `pynput` (XTest with dynamic keymap remapping) | Needs an X11 display and `DISPLAY` set. |
| Linux Wayland | `evdev` | `wtype` or `ydotool` | Needs read access to `/dev/input/event*` (usually the `input` group). GNOME restricts `wtype`; use `ydotool` there. `wtype` works on wlroots/Sway/Hyprland and supported KDE sessions; `ydotool` is the universal fallback. |

Run `localdictate doctor` to check permissions, the selected hotkey and injector backends, the microphone, and the model cache.

## Install

From the repository root:

```bash
python -m venv .venv

# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows cmd:         .venv\Scripts\activate.bat
# macOS/Linux:         source .venv/bin/activate

python -m pip install -e .
# OR
uv pip install -e .
```

If you do not activate the virtual environment on Windows, use `.venv\Scripts\localdictate.exe` in place of `localdictate`.

On Linux Wayland, install `wtype` or `ydotool` with your package manager. For `ydotool`, make sure `ydotoold` is running and `/dev/uinput` is accessible. Your user must also be able to read `/dev/input/event*` for global hotkeys under Wayland.

## Quick start

```bash
localdictate doctor            # check permissions, backends, microphone, and model cache
localdictate download-model    # one-time network download of the configured model
localdictate test-inject       # 3-second countdown, then types "Hello World! — Café 123"
localdictate run               # start the dictation daemon (default command)
localdictate run --config ./config.toml
```

`download-model` is the only command that uses the network. `run` loads the model with `local_files_only=True` and sets `HF_HUB_OFFLINE=1`, so it works with networking disabled. If the model is missing, `run` exits with a message that tells you to run `download-model`.

For `test-inject`, click the target window during the 3-second countdown. The text is typed into the focused window, without using the clipboard.

## Commands

```text
usage: localdictate [-h] [--version] [--config PATH] [--debug-transcripts]
                    {run,download-model,list-devices,doctor,test-inject} ...
```

| Command | Purpose |
| --- | --- |
| `run` | Start the background hotkey dictation daemon. This is the default when no command is given. |
| `download-model` | Download the configured Whisper model into the local cache. The only network-using command. |
| `list-devices` | List PortAudio microphone indices, input channels, default sample rates, and host APIs. |
| `doctor` | Check OS permissions, hotkey and injection backends, audio devices, and the offline model cache. Returns exit code 1 if a required check fails. |
| `test-inject` | Wait 3 seconds, then inject `Hello World! — Café 123` into the focused window. |

`--config PATH` and `--debug-transcripts` can appear before or after the command:

- `--config PATH`: use a specific `config.toml`. A missing explicit file is an error.
- `--debug-transcripts`: write transcribed speech to the log. Off by default. Without this flag, transcripts are never logged.
- `--version`: print the LocalDictate version (global option, used without a command).

Press `Ctrl+C` in the terminal to stop `run`.

## Configuration

LocalDictate looks for configuration in this order:

1. `--config PATH`
2. OS-standard path:
   - Windows: `%APPDATA%\LocalDictate\config.toml`
   - Linux/macOS: `~/.config/localdictate/config.toml`
3. Otherwise, it creates a documented default `config.toml` at the OS-standard path.

See [`config.example.toml`](config.example.toml) for all sections and defaults. The file uses TOML. One non-standard convenience is supported: `device_index = null` means the system default input device, as the example shows.

Frequently changed settings:

```toml
[general]
audio_feedback = true              # start/stop/cancel chimes

[hotkey]
combination = "<ctrl>+<shift>+<space>"
mode = "toggle"                    # "toggle" or "hold"
cancel_key = "<esc>"               # cancels while recording

[audio]
device_index = null                # null = system default; see "localdictate list-devices"
auto_stop_silence_seconds = 0.0    # >0 stops after N seconds of silence

[transcription]
model_size = "base.en"             # run "download-model" again after changing this
model_dir = "~/.local/share/localdictate/models"
language = "en"                    # ISO-639-1 code or "auto"
vad_filter = true                  # built-in Silero VAD

[injection]
backend = "auto"                   # "auto", "win32_unicode", "macos_quartz", "pynput", "wtype", "ydotool"
char_delay_ms = 2.0                # pause between chunks; helps Electron apps
chunk_size = 16                    # characters per injected batch
modifier_release_timeout_ms = 500  # wait for held Ctrl/Shift/Alt/Cmd to clear
sanitize_newlines = true           # replace newlines with spaces so chat apps do not submit early
```

In `run` mode, the model is loaded once at startup and warmed up with 0.5 seconds of silence before the daemon reports that it is ready.

## How injection avoids the clipboard and accidental shortcuts

Before typing, the injector waits for physical modifier keys from the hotkey chord to be released, up to `modifier_release_timeout_ms`. If a modifier is still held after the timeout, it sends a synthetic key-up event. This prevents text such as `w` or `t` from being interpreted as `Ctrl+W` or `Ctrl+T`.

By default, newlines in a transcript become spaces, so dictating into Slack, Discord, or a web chat does not send the message early. Set `sanitize_newlines = false` only when you want newlines to be sent as Enter key presses.

Text is sent in chunks of `chunk_size` characters with a short pause between chunks. This pacing reduces dropped characters in Chromium and Electron apps. On Windows, batches are also capped at 32 characters; on macOS, a single Quartz event is capped at 20 UTF-16 code units.

The clipboard is never touched on any backend.

## First real dictation session

Use this checklist with a real physical hotkey and microphone:

- [ ] Run `localdictate doctor` and fix every `FAIL`. Read any `WARN`.
- [ ] Start `localdictate run` from the same privilege level as the target app. On Windows, use an Administrator terminal if the target app is elevated.
- [ ] Focus a plain text editor, such as Notepad or TextEdit, and put the cursor in the document.
- [ ] **Start:** press `Ctrl+Shift+Space` once (toggle mode). You should hear the start chime and see `Recording started` in the terminal.
- [ ] **Speak:** say one short sentence with punctuation, for example: "Hello world. This is a local dictation test with numbers like 123."
- [ ] **Stop:** press `Ctrl+Shift+Space` again. In hold mode, release the keys instead. You should hear the stop chime, then see the transcript appear in the editor after about one second. Focus should stay in the editor.
- [ ] **Release slowly:** repeat once, but keep holding `Ctrl` or `Shift` for a moment after stopping. No browser tabs should close and no app shortcuts should fire.
- [ ] **Cancel:** start recording, then press `Esc`. You should hear the cancel chime and see no text appear.
- [ ] **Chat and IDE safety:** repeat the sentence in Slack, Discord, VS Code, and a terminal. No message should send by itself, and the text should arrive in order without missing letters.
- [ ] **Silence and short taps:** start and stop within a fraction of a second, then try stopping after silence. Nothing should be typed and no Whisper hallucination should appear.
- [ ] **Clipboard check:** copy a known value, dictate once, then paste. The value should still be the copied value. A clipboard history manager should show no new entry.
- [ ] **Microphone recovery:** unplug the microphone, trigger dictation once, and plug it back in. The daemon should log an error but stay running. The next trigger should record normally.

If the hotkey does nothing, check for a conflicting global shortcut and confirm the listener in `localdictate doctor`. On Wayland, confirm that your user can read `/dev/input/event*`. If no text appears, check the terminal log for an injection error; on Windows, check whether the target app is elevated.

## Measured latency

Measured on the development machine in December 2026:

| Item | Value |
| --- | --- |
| Machine / OS | Windows 11, Intel64 Family 6 Model 183, 32 logical CPUs |
| Model | `base.en`, `compute_type = "int8"`, device `auto` resolved to CPU |
| Speech clip | 9.34 seconds of synthesized speech; 99-character transcript |
| Model load + 0.5 s warmup | 0.92 s (startup only; not part of stop-to-text) |
| Transcription only, 5 runs | median **0.869 s**; range 0.861–0.955 s |
| Stop-to-text through the daemon, 3 runs | median **0.936 s**; range 0.920–0.936 s |
| Target | 1.5 s |
| Result | **Met** for this clip, with about 0.56 s median headroom |

"Stop-to-text" was measured from the stop hotkey event to the complete transcript being visible in a focused Tk text window. The runs used the real state machine, real offline `base.en` transcription, and real Windows `SendInput` injection. All three transcripts matched, and a clipboard sentinel stayed unchanged.

This is a single-machine result with synthetic speech. Real microphones, longer recordings, slower CPUs, or different models will change the timing. Run your own test with your hardware, model, and speech style before relying on a latency target.

## Development and tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The test suite covers:

- configuration parsing and defaults;
- audio capture, validation, resampling, auto-stop, and device recovery with a fake stream;
- hotkey matching and the daemon state machine;
- fake-backend tests for the macOS Quartz and Linux `wtype` / `ydotool` / `pynput` injectors;
- offline model loading, warmup, and transcript sanitization;
- CLI parsing, `doctor`, `list-devices`, `test-inject`, and offline `run` behavior.

The Windows `SendInput` backend, the real `pynput` listener on Windows, the real offline `base.en` model, and the real CLI were also exercised on this machine. The macOS and Linux backends have automated tests with fakes and mocks, but they were not run on real macOS or Linux hosts here.

## Project layout

```text
localdictate/
├── .gitignore
├── README.md
├── pyproject.toml
├── config.example.toml
├── src/localdictate/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── audio.py
│   ├── transcriber.py
│   ├── hotkey.py
│   └── injectors/
│       ├── __init__.py
│       ├── base.py
│       ├── win32.py
│       ├── macos.py
│       └── linux.py
└── tests/
```

## Privacy and limits

- LocalDictate is a CLI daemon. It has no GUI, tray icon, cloud fallback, or clipboard fallback.
- Transcription is local and happens after recording stops; it is not streaming dictation.
- `run` does not open network sockets. Only `download-model` uses the network.
- Transcript text is never logged unless you pass `--debug-transcripts`.
- Speech recognition is not perfect. Check names, numbers, and technical terms before sending.
- Linux Wayland support depends on compositor support for `wtype` or on a working `ydotool` setup.
