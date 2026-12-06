# Codebase map

Voclaude runs the tray, inference worker, and Voclaude window in separate
processes. [Build and install](../README.md#build-from-source).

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
