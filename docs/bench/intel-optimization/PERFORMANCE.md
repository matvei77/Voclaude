# Intel performance baselines

Measured 2026-11-08 on Core Ultra 5 125H (Arc iGPU, NPU3720), using
transcribe.cpp 0.4.1 (native commit `4d7c1cc`) and Parakeet Ultra Q6_K.
Model SHA-256:
`ba146253d9b5eb7c729dfa897174cb5bad0a7d05129863805e0caf7d571c7493`.

## CPU and Arc

Median wall time in ms. Each clip had one shape warmup and five measured
passes. CPU and Arc ran sequentially under uncontrolled background load.
Native calls used token timestamps. The worker also ran the Russian recheck.

| Workload | English (10.2 s) | Russian (12 s) | Mixed (19.34 s) |
|---|---:|---:|---:|
| Native CPU, automatic threads | 678.7 | 863.0 | 1266.4 |
| Native Arc Vulkan, automatic threads | 279.9 | 343.7 | 454.7 |
| Voclaude worker on Arc | 455.8 | 349.2 | 521.7 |
| Native Arc encoder phase | 190.6 | 244.8 | 328.1 |

Cached native Arc load took about 631 ms. Worker preload took about 1992 ms
including four silent warmups. One paced replay per clip gave 441.1, 291.7 and
408.0 ms from stop to final worker reply. Replay excludes microphone, UI and
clipboard time. Three observations cannot establish a latency percentile.

The scheduling screens matched the Arc reference text on all 405 measured
calls across 27 processes. Larger submission batches generally ran slower.
Two host threads improved the mixed clip in one matrix and slowed English.
Keep the defaults. Profile GPU operators and synchronization before tuning
again. Compare performance candidates against the same device, weights and
quality settings, and check for fallback and text changes.

Peak sampled process-tree private commit was about 0.71 GB for native CPU,
1.14 GB for native Arc, 1.25 GB for the Arc worker screen and 1.17 GB for the
paced replay (decimal GB). Whole-app memory against the 2,000,000,000-byte
target remains unverified. Private commit, resident memory and shared driver
allocations overlap and cannot be summed as unique physical memory.

## NPU feasibility

OpenVINO ran the first encoder feed-forward block (two learned projections
and Swish) on synthetic inputs. The test dequantized the frozen Q6_K weights
with ggml. Timings include host I/O and output copy. Each shape had five
warmups and 30 measured calls after compile and first execution.

| Encoder frames | CPU F32, four threads | OpenVINO GPU | OpenVINO NPU |
|---|---:|---:|---:|
| 60 | 3.116 ms | 0.757 ms | 1.604 ms |
| 150 | 8.793 ms | 1.916 ms | 2.350 ms |
| 375 | 22.082 ms | 5.033 ms | 4.467 ms |

Profiling confirmed NPU execution of the matrix multiplies and activation.
Relative RMS difference from CPU F32 was about 0.22% on GPU and 0.034–0.043%
on NPU. Test a static encoder graph with the same weights and keep decoding
on CPU for the initial experiment. Full encoder execution, recognition
quality, energy and end-to-end NPU performance remain unmeasured.

These baselines use the official runtime. The [phrase-bias evaluation](QUALITY-Q1-PHRASES.md)
covers the patched DLL. Its identity and phrase-enabled cost on Arc still
need a matched run.
