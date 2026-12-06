## Codebase overview

Voclaude is a Windows tray app for local dictation. The default engine is
Parakeet Ultra Q6_K via transcribe.cpp on Vulkan or CPU. Qwen3-ASR via Candle
runs on CPU or on NVIDIA GPUs with the `cuda` feature.

The tray captures audio, sends segments to a `--worker` child, and copies
the finished text to the clipboard. The local OpenAI-compatible API at
`127.0.0.1:7770` shares the inference worker. The Voclaude window runs in a
separate `console --ipc` process. Manage Parakeet phrase bias in the Names
tab or with `voclaude phrases`.

Run `.\fetch-transcribe.ps1` and `cargo build --release` in the same shell.
Use `.\package.ps1 -Installer -PatchedTranscribe` to build the ZIP and the
one-click Inno Setup installer with the phrase-bias DLL. For the CUDA variant
(Qwen on NVIDIA GPUs), run `.\fetch-cuda.ps1` first and add `-Cuda`. Set
`VOCLAUDE_HOME` to isolate the config, data and cache for a test profile.

See the [codebase map](docs/CODEBASE_MAP.md) and [benchmarks](docs/bench/README.md).
