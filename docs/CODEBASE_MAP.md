# Codebase map

Voclaude runs the tray, inference worker, and Voclaude window in separate
processes. [Build and install](../README.md#build-from-source).

The tray process owns the microphone, hotkeys, clipboard, history and local
API. The worker process owns the speech model. Unloading the model means the
worker exits, which returns all GPU and host memory and keeps a crash in the
model runtime away from the recorder. The window process starts when it is
opened, ends when it is closed, and gets live status over a pipe.

```
tray process (voclaude.exe)                              worker process (voclaude.exe --worker)
┌────────────────────────────────────────────────┐       ┌─────────────────────────────────────┐
│ global hotkey (F4) ──► event loop (app.rs)     │ JSON  │ Engine (inference/mod.rs)           │
│ tray icon + menu (tray.rs)      │              │ lines │   Parakeet: transcribe.cpp / ggml   │
│ window process (console_host.rs)│              │ over  │     Vulkan GPU or per-ISA CPU       │
│ local API :7770 (api.rs)        ▼              │ pipes │   Qwen3-ASR: candle (CUDA or CPU)   │
│ mic ─► CPAL ─► 16 kHz ─► segmenter ────────────┼───────┼─► transcribe one segment ─► text    │
│          (audio/)        │      journal        │       │                                     │
│                          ▼     (session.rs)    │◄──────┤ exits after idle_unload_seconds     │
│ clipboard ◄── join segments + format           │       └─────────────────────────────────────┘
│ history.json (history.rs)                      │
└────────────────────────────────────────────────┘
```

## Tray and dictation

1. [main.rs](../src/main.rs) selects the CLI, tray, worker or window entry point.
   [instance.rs](../src/instance.rs) limits the tray to one instance per profile.
2. [app.rs](../src/app.rs) handles events from [hotkey.rs](../src/hotkey.rs),
   [tray.rs](../src/tray.rs), the window and the API.
3. [capture.rs](../src/audio/capture.rs) takes CPAL input through an SPSC ring
   buffer. The writer downmixes and resamples to 16 kHz mono, then writes
   raw float samples. With streaming enabled, [segmenter.rs](../src/audio/segmenter.rs)
   closes audio ranges at pauses and the writer emits `SegmentReady`.
4. The tray sends those ranges to the inference worker as they become ready.
   When recording stops, the tray queues the remaining audio and joins the
   results in recording order.
5. The tray copies the formatted result or the path to a long transcript.
   [history.rs](../src/history.rs) stores entries. [session.rs](../src/session.rs)
   journals segment bounds and results so recovery can reuse finished work.

## Inference and API

- [worker.rs](../src/worker.rs) manages the `--worker` child over JSON lines
  on stdin and stdout. It starts the child on demand and stops it after
  the configured idle period to release model memory.
- [inference/mod.rs](../src/inference/mod.rs) selects the engine.
  [parakeet.rs](../src/inference/parakeet.rs) uses transcribe.cpp for Parakeet
  Ultra on Vulkan or CPU. It can recheck low-confidence Latin text for
  Russian and apply the configured phrase list. The release DLL supports
  bounded phrase bias. [Phrase evaluation](bench/intel-optimization/QUALITY-Q1-PHRASES.md).
- [qwen.rs](../src/inference/qwen.rs) loads the optional Qwen3-ASR engine.
  [candle_backend.rs](../src/inference/candle_backend.rs) implements the model
  with Candle. The `cuda` feature enables inference on NVIDIA GPUs.
- [api.rs](../src/api.rs) binds to `127.0.0.1:7770` by default. It decodes
  files, submits audio ranges through the tray to the same worker, and
  returns the requested format. [API reference](API.md).
- [bench.rs](../src/bench.rs) benchmarks Qwen and Whisper.
  [parakeet_smoke.rs](../examples/parakeet_smoke.rs) tests the native Parakeet runtime.

## Window and settings

- [console_host.rs](../src/console_host.rs) starts `voclaude console --ipc` on
  demand. [console/ipc.rs](../src/console/ipc.rs) defines JSON-line messages
  for live status, focus, history updates and window commands.
- [console/mod.rs](../src/console/mod.rs) runs the egui window. The window
  reads history, settings and logs from disk. The tray handles history
  deletions. Closing the window ends its process.
- [config.rs](../src/config.rs) resolves profile paths, defaults and validation.
  [config_edit.rs](../src/config_edit.rs) preserves TOML comments when it
  writes settings. The tray reloads valid changes from disk.
- [phrases.rs](../src/phrases.rs) implements `voclaude phrases list|add|remove|suggest|check`.
  The Names tab uses the phrase list in `config.toml`.

Use `VOCLAUDE_HOME` for a test profile. Give the profile its own hotkeys and
API port if another tray instance is running.

## Files

| File | Purpose |
|---|---|
| `src/main.rs` | Entry point: CLI commands, tray app, `--worker`, `console`. |
| `src/app.rs` | Tray event loop and recording state machine. |
| `src/worker.rs` | Starts and talks to the `--worker` child (JSON lines); the child's command loop. |
| `src/api.rs` | Local HTTP API and the `voclaude transcribe` client. |
| `src/config.rs` | `config.toml`: profile paths, defaults, validation, legacy migration. |
| `src/config_edit.rs` | Edits `config.toml` with `toml_edit`, keeps comments, writes only valid settings. |
| `src/phrases.rs` | `voclaude phrases list\|add\|remove\|suggest\|check`. |
| `src/history.rs` | `history.json` store. |
| `src/session.rs` | Crash-recovery journal of segment bounds and results. |
| `src/instance.rs` | One tray app per profile (data folder); a second launch opens the window. |
| `src/hotkey.rs` | Global hotkey registration and handling. |
| `src/tray.rs` | Tray icon and menu. |
| `src/autostart.rs` | "Start with Windows": the per-user Run key value `Voclaude`. |
| `src/profile.rs` | Opt-in worker profiling: `VOCLAUDE_WORKER_PROFILE=1`. |
| `src/bench.rs` | `--bench` for the Qwen and Whisper engines. |
| `src/console_host.rs` | Tray side of the window: starts it, sends status, receives commands. |
| `src/audio/capture.rs` | CPAL capture and the writer thread (downmix, resample to 16 kHz, write to disk). |
| `src/audio/ring_buffer.rs` | Lock-free SPSC ring buffer between the audio callback and the writer. |
| `src/audio/processing.rs` | Shared audio helpers (resampling, conversion). |
| `src/audio/segmenter.rs` | Cuts the recording into segments at pauses. |
| `src/inference/mod.rs` | Engine selection and the common engine interface. |
| `src/inference/parakeet.rs` | Parakeet Ultra through transcribe.cpp; Russian re-check; phrase bias. |
| `src/inference/qwen.rs` | Qwen3-ASR engine lifecycle (download, load, unload). |
| `src/inference/candle_backend.rs` | Qwen3-ASR model in Candle (audio encoder, text decoder, MRoPE). |
| `src/inference/candle_audio.rs` | Mel spectrogram for Qwen3-ASR. |
| `src/inference/candle_tokenizer.rs` | Qwen3-ASR tokenizer loading and prompt construction. |
| `src/inference/whisper_engine.rs` | Whisper large-v3-turbo, used only by `--bench`. |
| `src/console/mod.rs` | The Voclaude window (egui): layout, status strip, tab switching. |
| `src/console/ipc.rs` | JSON-line messages between the tray and the window. |
| `src/console/dictations.rs` | Dictations tab. |
| `src/console/names.rs` | Names tab: phrase list, spellings worth adding, check. |
| `src/console/model.rs` | Model tab: engine choice and that engine's settings. |
| `src/console/settings.rs` | Settings tab: startup, hotkeys, text, live transcription, storage. |
| `src/console/api_tab.rs` | API tab: status, port, token, copyable snippets. |
| `src/console/log_tab.rs` | Log tab: newest log file, level filter. |
| `src/console/theme.rs`, `widgets.rs`, `localtime.rs` | Window style, shared widgets, local time display. |
| `vendor/candle-core`, `vendor/candle-kernels` | Patched Candle: compute 7.5 kernels without the MoE kernels. |
| `fetch-transcribe.ps1` | Downloads the transcribe.cpp runtime and sets `TRANSCRIBE_DIR`. |
| `fetch-cuda.ps1` | Downloads CUDA 13.1 parts for the CUDA build and sets `CUDA_PATH`. |
| `build-transcribe-patched.ps1` | Builds the phrase-bias `transcribe.dll` from `docs/bench/intel-optimization/native/`. |
| `package.ps1`, `installer/voclaude.iss`, `install.ps1` | Zip, Inno Setup installer, one-command install. |
