# Roadmap

- Reduce tray memory and page history in the Voclaude window. [Issue #7](https://github.com/matvei77/Voclaude/issues/7).
- Qualify Parakeet on laptop NPUs and measure whole-app memory.
  [Issue #2](https://github.com/matvei77/Voclaude/issues/2) · [Intel benchmarks](bench/intel-optimization/PERFORMANCE.md).
- Build a hand-corrected Russian and English code-switching set. Use it to
  test the Russian recheck and language-boundary segmentation.
  [Model survey](bench/2026-10-23-model-survey.md).
- Evaluate optional local text cleanup against the raw transcript. Keep
  language switches, names and the speaker's intended meaning.
- Add optional paste at the cursor, with clipboard output as a fallback.
- Evaluate a live segment stream, a history endpoint and token-protected LAN
  access for the local API.
- Add Windows toast support and sign the installer.
- Bring up the macOS tray and hotkey event loop and qualify Parakeet there.
