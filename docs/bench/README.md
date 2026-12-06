# Benchmarks

- [Model survey](2026-10-23-model-survey.md) covers the choice of Parakeet
  Ultra Q6_K, read-speech error rates, throughput and language switching.
- [Phrase bias](intel-optimization/QUALITY-Q1-PHRASES.md) covers the release
  DLL and the evaluation of listed terms.
- [Intel performance](intel-optimization/PERFORMANCE.md) covers Core Ultra
  CPU and Arc baselines and an OpenVINO NPU kernel experiment.

## Qwen and Whisper, 2026-09-04

The optional Qwen engine uses Candle. Whisper is available in `--bench`.
The original GPU comparison used 12 recordings (29 minutes) on an RTX 3060.
The set had no human reference. Reviewers compared output with Qwen F16.

- Qwen3-ASR-1.7B Q8_0 reached 31.9× realtime. Q4_K reached 42.5× but lost
  most of a 10-minute file. Q8_0 kept the text close to F16.
- Whisper large-v3-turbo reached 27.7×. It dropped the Russian passage in
  a mixed recording and generated text for a non-speech file.
- Previous-segment context yielded 1.28 s mean and 2.72 s max simulated
  stop-to-result latency versus 1.24 s and 2.50 s without context. It also
  added a sentence at a segment boundary. The default leaves context off.
- On an i5-13600K, Qwen3-ASR-1.7B Q8_0 reached 2.3× on three files (158 s).
  On a virtual Apple M1, it reached 4.6× on the 11 s `jfk.wav` clip. The
  Metal result covers Qwen inference only.
