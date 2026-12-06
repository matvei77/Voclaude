# Voclaude

Voclaude is a Windows tray app for local dictation. It transcribes microphone
audio as you speak and copies the finished text to the clipboard. Nothing is
sent to a server. It recognizes 25 European languages and keeps up when you
switch language in the middle of a sentence.

- Default engine: [Parakeet Ultra](https://huggingface.co/handy-computer/parakeet-ultra-gguf)
  via transcribe.cpp on a Vulkan GPU or CPU.
- No Python, no cloud account, no CUDA toolkit.
- Local API for transcribing files with the same model.

## Install (Windows)

**One click:** download
[voclaude-setup.exe](https://github.com/matvei77/Voclaude/releases/latest/download/voclaude-setup.exe)
and run it.

**One command**, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/matvei77/Voclaude/master/install.ps1 | iex
```

Either way there are no questions and no administrator prompt. Voclaude
installs into `%LOCALAPPDATA%\Programs\Voclaude`, starts, and starts again
every time you sign in to Windows (switch that off in Settings). Run the
installer again to update; your settings, history and names stay.

If Windows shows "Windows protected your PC", click **More info**, then
**Run anyway**. The installer is not code-signed yet.

A Voclaude icon appears in the system tray (the bottom-right corner, next to
the clock). Windows 11 often hides new tray icons behind the `^` chevron
("Show hidden icons"). Drag the Voclaude icon onto the taskbar to keep it
visible.

On the first dictation, Voclaude downloads the speech model (about 0.6 GB)
from Hugging Face into `%USERPROFILE%\.cache\huggingface\hub`. This happens
once and takes a few minutes. The first run on a GPU also compiles the GPU
programs once (about 10 s). Later starts load the model in 1 to 2 s.

Prefer no installer? The `voclaude-vX.Y.Z-<hash>.zip` on the
[Releases](https://github.com/matvei77/Voclaude/releases) page unzips
anywhere. Run `voclaude.exe` from that folder.

This installer is all most people need: Parakeet uses any GPU through
Vulkan, NVIDIA included. Only to run the optional
[Qwen engine](#settings) on an NVIDIA GPU, install
[voclaude-cuda-setup.exe](https://github.com/matvei77/Voclaude/releases/latest/download/voclaude-cuda-setup.exe)
instead (about 470 MB, the CUDA runtime included). It replaces the standard
install and keeps your settings.

### Requirements

| | Minimum |
|---|---|
| Windows | Windows 10 or 11, 64-bit |
| CPU | 64-bit with AVX2 (Intel since 2013, AMD since 2015) |
| GPU (optional) | Any NVIDIA, AMD or Intel GPU with a Vulkan driver and about 1 GB of free video memory |
| Microphone | Any. In Windows Settings, Privacy, Microphone, allow desktop apps. |
| Disk | 0.7 GB for the model and the app |
| Internet | Once, for the model download |

Without a usable GPU, Voclaude uses the CPU. On a desktop CPU this is still
far faster than speech (see [Speed](#speed-and-latency)).

## Use it

1. Press **F4**. The tray icon turns red. Speak.
2. Press **F4** again. The icon returns to normal and the text is on the clipboard.
3. Press **Ctrl+V** in any program to paste.

Left-click the tray icon or press **Ctrl+Shift+H** to open the Voclaude
window. The window runs in a separate process and exits when closed.
The Dictations tab lets you search, copy and delete entries. Use Names for
phrase bias, Model to switch engines, Settings to change hotkeys and storage,
and API and Log for connection details and diagnostics. Both hotkeys can be
changed in Settings.

The model runs in a worker process that exits after 60 s without work. While
idle, Voclaude uses no video memory and about 20 MB of RAM. It shows no
notifications: the tray icon turns red while it records.

Voclaude journals completed segments while recording. Use **Recover Last
Recording** in the tray menu to retry an unfinished dictation. By default,
recordings longer than 10 minutes or transcripts longer than 20,000
characters go to a text file. The clipboard then holds the file path.

## Languages

Parakeet Ultra recognizes 25 languages and detects the language of each
segment by itself:

Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French,
German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish,
Portuguese, Romanian, Russian, Slovak, Slovene, Spanish, Swedish, Ukrainian.

Output is punctuated and cased. The model transcribes what it hears and does
not translate.

**Mixed languages.** Each segment is recognized in its own language, so an
English sentence, a Russian sentence and another English sentence come out in
their own alphabets. A short Russian phrase inside an English sentence is also
caught: words the model was unsure of are decoded again on their own
(`parakeet_recheck`).

### Accuracy

Word error rate on FLEURS read speech, 40 clips per language, human
references, lower is better (measured 2026-10-23, details in
[docs/bench/2026-10-23-model-survey.md](docs/bench/2026-10-23-model-survey.md)):

| Model | ru | en | de | fr | nl | average |
|---|---|---|---|---|---|---|
| **Parakeet Ultra Q6_K** (default) | 5.1 | 4.7 | 4.7 | 5.0 | 7.3 | 5.4 |
| Qwen3-ASR-1.7B (optional engine) | 5.0 | 3.6 | 5.3 | 4.4 | 7.4 | 5.1 |
| *Cloud: Voxtral Small Transcribe 3* | 0.7 | 1.7 | 1.0 | 2.5 | 1.2 | 1.4 |
| *Cloud: Gemini 4 Argon* | 2.1 | 3.3 | 3.2 | 3.0 | 3.5 | 3.0 |

The honest gap: on read speech, the cloud models tested make about 1.7 to 4
times fewer errors (average 1.4 to 3.2 percent, against 5.4 for Parakeet).
In a blind reading of a 58-minute Russian and English meeting, readers
preferred Parakeet over Qwen3-ASR-1.7B in 45 segments and Qwen in 24, with
54 ties or uncertain verdicts.

## Speed and latency

### How the latency works

Voclaude does not wait for you to finish and then transcribe the whole
recording. While you speak, the recorder cuts the audio into segments:

1. A segment is at least 6 s long.
2. After that, the first pause of 0.5 s closes the segment.
3. If no pause comes, the segment is cut at its quietest point before 45 s.

Each closed segment goes to the speech model immediately, while you keep
talking. When you press the stop key, only the last open segment is still
untranscribed. The wait you notice is the time to transcribe that one segment,
plus joining the text and writing the clipboard.

Measured on the development machine (RTX 3060, Vulkan) from the app's own logs
on 2026-10-29, 40 dictations of 1 to 32 segments: the wait from the stop key
to the clipboard was 0.04 to 0.56 s, with one outlier at 1.32 s. A short last
segment finishes in well under 0.1 s. The model loads in 0.8 to 2.1 s, but
that happens while you speak the first words, because the worker starts when
the recording starts.

### Throughput

"Realtime factor" is audio seconds transcribed per second of compute. 100x
means one minute of speech in 0.6 s.

| Hardware | Parakeet Ultra Q6_K | Wait per 20 s segment |
|---|---|---|
| NVIDIA RTX 3060, Vulkan | about 145x on a 58-minute meeting (170 live segments), up to 182x on short segments | under 0.15 s |
| Intel i5-13600K, CPU | about 26x | about 0.8 s |

See the [Intel benchmarks](docs/bench/intel-optimization/PERFORMANCE.md) for
measured Core Ultra CPU and Arc results.

The optional Qwen3-ASR-1.7B engine runs at about 29x on the RTX 3060 (CUDA)
and 2.5x on the i5-13600K. Anything above about 1.5x keeps up with speech,
because segments are transcribed while you talk. Numbers are from
[docs/bench/](docs/bench/README.md).

## Settings

Change settings in the window (the Settings and Model tabs). They are stored
in a commented file, which you can also edit by hand ("Open config.toml" at the
bottom of Settings):

`%APPDATA%\voclaude\Voclaude\config\config.toml`

The most useful options:

```toml
hotkey = "F4"                   # start or stop recording
history_hotkey = "Ctrl+Shift+H"  # open the Voclaude window
add_trailing_space = true
capitalize_first = true
use_gpu = true                  # false = always use the CPU
engine = "parakeet"             # or "qwen" (see below)
parakeet_model = "handy-computer/parakeet-ultra-gguf/parakeet-ultra-Q6_K.gguf"
parakeet_recheck = true         # keep short Russian phrases inside English in Cyrillic
parakeet_phrases = []           # names to spell exactly: ["Qwen = Quan, Quen"] (see config.example.toml)
cpu_threads = 0                 # CPU threads for Parakeet, 0 = automatic
idle_unload_seconds = 60        # free the GPU this long after the last dictation
streaming = true                # transcribe segments while recording
segment_max_seconds = 45
segment_pause_seconds = 0.5
api_enabled = true
api_port = 7770
```

See [config.example.toml](config.example.toml) for every option with
comments. Saved changes apply within a few seconds, without a restart. A file
with an error is not applied: the window and the tray tooltip say why.

**Names and terms.** Parakeet can misspell names ("Quan" for Qwen). Add the
right spelling on the Names tab, or click the misspelled word on the
Dictations tab. The list is `parakeet_phrases` in the settings file, and a
terminal works too:

```powershell
voclaude phrases                          # list the entries
voclaude phrases add Qwen Quan Quen       # term, then how Parakeet misspells it
voclaude phrases suggest                  # spellings worth adding, from your history
voclaude phrases check                    # what the list changes on your recent recordings
voclaude phrases remove Qwen Quen         # drop a spoken form (or the whole term)
```

Only words Parakeet was unsure of are changed, Russian words never. Releases
ship the phrase-bias `transcribe.dll`. The [phrase evaluation](docs/bench/intel-optimization/QUALITY-Q1-PHRASES.md) found 21 of 25 labeled misspellings fixed on Vulkan with zero false edits. A build from source has
the official DLL, which replaces only the listed spellings, unless you package
it with `package.ps1 -PatchedTranscribe`.

**Hotkey format.** Modifiers `Ctrl`, `Alt`, `Shift`, `Win` joined with `+`,
then a key: letters, digits, `F1` to `F12`, `Space`, `Enter`, `Tab`, `Escape`,
numpad keys and punctuation. Examples: `F4`, `Win+C`, `Ctrl+Shift+Space`.

**Other Parakeet files.** The same Hugging Face repository has `Q8_0`
(740 MB, same accuracy, 40 percent slower on the CPU) and `Q4_K_M` (486 MB,
same accuracy and speed as Q6_K). A local `.gguf` path also works.

**The Qwen engine.** `engine = "qwen"` switches to
[Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) through pure
Rust inference (candle). It is a little better on English and worse on mixed
Russian and English, and it is 2 GB. On the GPU it needs the CUDA build
([voclaude-cuda-setup.exe](https://github.com/matvei77/Voclaude/releases/latest/download/voclaude-cuda-setup.exe),
about 470 MB with the CUDA runtime: NVIDIA GTX 16xx or RTX 20xx or newer, 6 GB
of video memory, a driver from December 2025 or newer for CUDA 13.1). On the
CPU it runs in every build.

## Local API

While Voclaude runs, it serves an OpenAI-compatible transcription endpoint on
`http://127.0.0.1:7770`. Only programs on the same computer can reach it. The
endpoint uses the same loaded model as dictation, decodes audio and video
files (wav, mp3, flac, ogg, m4a, mp4, mov, mkv, and anything else through
`ffmpeg` when it is installed), and adds results to Dictations by default.
Send `history=false` to skip the history entry and unsure-word log. The API
tab in the window shows the address and has a ready-to-copy prompt for agents.

```
voclaude transcribe meeting.mp4
curl -F file=@clip.wav http://127.0.0.1:7770/v1/audio/transcriptions
```

Any OpenAI Whisper client works when its base URL is
`http://127.0.0.1:7770/v1`. Set `api_token` in the settings to require a
bearer token, or `api_enabled = false` to turn the API off. Full reference:
[docs/API.md](docs/API.md).

## Command line

`voclaude.exe` is also a command-line tool. On Windows it attaches to the
terminal it was started from.

| Command | Purpose |
|---|---|
| `voclaude --version` | Version and git hash |
| `voclaude --validate` | Load the configured model, check the GPU and the microphone, exit |
| `voclaude --list-models` | The default Parakeet file and the Qwen tiers |
| `voclaude --test audio.wav` | Transcribe one file with the configured engine and print the text |
| `voclaude transcribe <file>...` | Send files to the running app's API and print the text |
| `voclaude phrases ...` | List, add, remove, suggest and check names (see [Settings](#settings)) |
| `voclaude console` | Open the Voclaude window (the running app opens it) |
| `voclaude --bench <dir>` | Benchmark harness (Qwen and Whisper engines only) |

Options for `--validate` and `--test`: `--cpu`, `--gpu`, `--engine parakeet|qwen`,
`--parakeet-model <spec>`, `--threads N`, `--model-tier fast|best`.

## Build from source

### Windows

Prerequisites:

- [Rust](https://rustup.rs) 1.88 or newer.
- Visual Studio Build Tools 2022 with the "Desktop development with C++"
  workload. Cargo needs the MSVC linker, and `fetch-transcribe.ps1` needs
  `dumpbin.exe` and `lib.exe` from the same toolset.
- Git.

Build:

```powershell
git clone https://github.com/matvei77/Voclaude.git
cd Voclaude
.\fetch-transcribe.ps1     # once per shell: downloads the transcribe.cpp runtime, sets TRANSCRIBE_DIR
cargo build --release
.\target\release\voclaude.exe
```

`fetch-transcribe.ps1` downloads the official transcribe.cpp 0.4.1 Windows
runtime (CPU and Vulkan DLLs, checksum verified) into `vendor/` and exports
`TRANSCRIBE_DIR` for the current shell. Run it again in every new shell before
`cargo build`, otherwise Cargo compiles transcribe.cpp from source without
Vulkan.

The default build needs no CUDA toolkit. Parakeet runs on Vulkan or the CPU,
and the Qwen engine runs on the CPU.

**CUDA build** (adds the Qwen engine on NVIDIA GPUs): it needs CUDA 13.
Either install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads),
or let `fetch-cuda.ps1` download only the parts the build needs (about 830 MB
from NVIDIA's redistributable archives, checksum verified, no administrator
rights) into `vendor\cuda\v13.1`:

```powershell
.\fetch-cuda.ps1             # optional: sets CUDA_PATH and PATH for this shell
.\package.ps1 -Cuda          # finds cl.exe through vswhere, builds with --features cuda
```

or `cargo build --release --features cuda` from a Visual Studio developer
shell (nvcc needs `cl.exe` on PATH).

**Packaging:**

```powershell
.\package.ps1                     # dist\voclaude-vX.Y.Z-<hash>.zip
.\package.ps1 -Installer          # also dist\voclaude-vX.Y.Z-setup.exe (needs Inno Setup 6)
.\package.ps1 -Cuda -Installer    # the CUDA variant: -cuda.zip and -cuda-setup.exe
.\package.ps1 -Installer -PatchedTranscribe   # what releases ship: with the phrase-bias transcribe.dll
```

The zip holds `voclaude.exe`, the transcribe.cpp DLLs, the MSVC runtime DLLs,
`config.example.toml` and a short README. The CUDA variant adds the CUDA
runtime DLLs, so recipients only need an NVIDIA driver.

### Linux

```bash
# Ubuntu / Debian
sudo apt install build-essential cmake pkg-config libasound2-dev libgtk-3-dev \
    libayatana-appindicator3-dev libxkbcommon-dev libxdo-dev
cargo build --release
./target/release/voclaude
```

On Linux, Cargo compiles transcribe.cpp from source and links it statically.
That build is CPU-only: the Vulkan backend is not enabled in `Cargo.toml` for
non-Windows targets. The Linux build has not been validated with the Parakeet
engine. Under Wayland, global hotkeys may need `GDK_BACKEND=x11`.

### macOS

```bash
cargo build --release --features metal
```

Compiles on Apple Silicon in CI (`.github/workflows/macos-smoke.yml`), where
the Qwen engine was measured on Metal. The tray and hotkey code has not been
run on a Mac, and Parakeet through Metal has not been measured.

### Continuous integration

- `ci.yml` builds and tests the standard Windows build on every push and pull
  request. No CUDA toolkit is involved.
- `release.yml` builds the zip and installer (with the phrase-bias
  `transcribe.dll`) when a `v*` tag is pushed, and the same for the CUDA
  variant, with CUDA 13.1 from `fetch-cuda.ps1`. Each installer is attached
  twice: with its version, and as `voclaude-setup.exe` or
  `voclaude-cuda-setup.exe` for a stable download link. A macOS build is
  attached on a best-effort basis.

## Architecture

The tray owns audio capture, the clipboard, history and the local API.
Its inference worker owns the model and exits after the configured idle
period. The Voclaude window starts on demand and receives live status over
a pipe. See the [codebase map](docs/CODEBASE_MAP.md).

Data on disk (all under `%APPDATA%\voclaude\Voclaude`): `config\config.toml`,
`data\history.json`, `data\session.json` (the crash-recovery journal),
`data\transcripts\`, `data\logs\`, and the recordings themselves as raw 16 kHz
`data\audio-<timestamp>.f32` files, kept for the last 10 dictations
(`audio_retention_count`).

See the [roadmap](docs/ROADMAP.md) for open work.

## Troubleshooting

**"Windows protected your PC" when running the installer.** The installer is
not code-signed. Click "More info", then "Run anyway".

**Nothing happens when I press F4.** Another program may own the F4 hotkey.
Change it in Settings, for example to `Ctrl+Shift+Space`. Hover the tray icon:
the tooltip shows the last error, such as a missing microphone.

**Voclaude does not start after I sign in.** Settings, Start with Windows must
be on and must say "this copy starts".

**No microphone found.** Check the default input device in Windows sound
settings, and that desktop apps may use the microphone (Settings, Privacy,
Microphone). Voclaude re-opens the device on every recording, so plugging in a
microphone later works without a restart.

**The first dictation takes long.** The model downloads once (0.6 GB). Watch
the tray tooltip. The transcription of that first dictation starts after the
download.

**It runs on the CPU although I have a GPU.** Run `voclaude --validate` in a
terminal. It prints the device transcribe.cpp picked. Update the GPU driver if
no Vulkan device is listed. Model, Device must be GPU.

**Russian came out in Latin letters.** Make sure `parakeet_recheck = true`
(the default) and that the Russian part is spoken with a short pause around it
when it is longer than a few words, so it gets its own segment.

**Something else.** The Log tab shows what happened; "Open logs folder" there
has the files. The newest `voclaude.log.YYYY-MM-DD` has the timeline of every
event.

## Credits and licenses

- Voclaude is MIT licensed.
- Speech model: [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra)
  by Moondream, a post-trained variant of NVIDIA's
  [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
  both licensed CC-BY-4.0. The GGUF conversion is
  [handy-computer/parakeet-ultra-gguf](https://huggingface.co/handy-computer/parakeet-ultra-gguf).
- Inference runtime: [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
  (MIT), built on ggml (MIT). Its license files ship in the `licenses` folder
  of every package.
- Optional engine: [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
  (Apache-2.0) through [candle](https://github.com/huggingface/candle).
