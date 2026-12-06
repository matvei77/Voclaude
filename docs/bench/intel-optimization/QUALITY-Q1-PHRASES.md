# Parakeet phrase bias evaluation

Evaluated 2026-11-08 with Parakeet Ultra Q6_K. PR #5 (`76e4bdb`) shipped the
bounded decoder bias. Manage `parakeet_phrases` in the Names tab or with
`voclaude phrases`. Releases build the [native patch](native/parakeet-phrase-bias-b3.patch)
with [build-transcribe-patched.ps1](../../../build-transcribe-patched.ps1).

## What changes

- **Setting `parakeet_phrases`** (default empty: no change). Each entry is a term, optionally
  with spoken forms: `"Hemingway = Hemengwe, Megway"`. Spoken forms are spellings Parakeet writes
  for the term when it mishears it.
- **Native: `transcribe.dll` B3** (patch `native/parakeet-phrase-bias-b3.patch` on
  transcribe-cpp-sys 0.4.1). Parakeet TDT greedy decoding now honors the existing C API field
  `RunOptions::vocabulary`. No ABI change. The bias is bounded:
  1. It acts only at a step where the acoustic argmax is not blank. Blank decisions and durations stay acoustic.
  2. It only re-ranks the model's own top-8 tokens. A token that continues a list spelling gets +4 logits.
  3. A spelling starts only where the acoustic best token also starts a word with the same first-letter case. A start piece other than the acoustic best needs 2 or more letters.
  4. A partial match ends after 3 encoder frames without progress, counted from the end of the last emitted token.
  5. The logits are not modified. The reported token confidence `p` stays the entropy of the unbiased distribution.
- **App: phrase re-check** in `src/inference/parakeet.rs`, after the Russian re-check:
  1. Candidates are Latin first-pass words that are shaky (the Russian re-check rule) or have
     `p < 0.97` and letter similarity >= 0.6 to a list spelling. A segment without candidates gets no extra decode.
  2. One extra decode of the same segment runs with the list as `vocabulary`.
  3. An edit replaces 1-3 candidate words with the term only when one of these is true:
     - The biased decode spells the term, or a spoken form, over the same time span, and the old words are >= 0.4 similar to that spelling.
     - The old words are exactly a spoken form.
  4. Russian re-check replacements take precedence. A change of case alone is never made. The term keeps its exact spelling.
  5. With the official DLL (no vocabulary support) only exact spoken forms apply, and the app logs one warning.

## Reference builds

The evaluation used `parakeet-ultra-Q6_K.gguf` with SHA-256
`ba146253d9b5eb7c729dfa897174cb5bad0a7d05129863805e0caf7d571c7493`.
Both builds enabled the Russian recheck and used the official ggml DLLs.

| Runtime | `transcribe.dll` SHA-256 |
|---|---|
| Official 0.4.1 (Q0) | `c00cbe50a845003f986d3ed0ee149c08f576d0f3cc54c5346033608185a000d5` |
| Evaluated B3 (Q1) | `4234e7aed27b6c266a2911e9261b59dbfe7d430b96c79380dc1026454123b305` |

## Invariants verified

| Check | Result |
|---|---|
| Unpatched rebuild B0 vs official `transcribe.dll` | byte-identical tokens, times and `p`, 153 pieces, Vulkan and CPU |
| B3 with empty vocabulary vs official | byte-identical, Vulkan and CPU |
| Q1 exe, no phrases vs Q0 exe (master `7fe28c3` + official DLL), Russian re-check on | byte-identical text: 296/296 pieces on Vulkan, 153/153 on CPU |
| Rust worker vs Python prototype of the acceptance rules | 296/296 pieces |
| Q1 no phrases vs Q0, whole clips through the app's own segmentation (`segment_all`) | identical text: 195/195 clips |
| Unit tests (`cargo test --release`, on main 0.6.0) | 50 passed (7 new) |

## Results

Evaluation sets (audio, manifests and edit lists are private):

- **names55:** 55 personal clips, 60 min, 153 pieces. 25 labelled misspellings of 7 list terms.
- **neg140:** 40 FLEURS-en, 40 FLEURS-ru, 20 synthetic RU/EN switch clips (human references), and
  40 personal clips without list terms. 31 min, 143 pieces.

The list has 16 terms. Spoken forms use leave-one-clip-out evaluation. A clip
never uses a form seen only in its own history entry.

| Config | names55 fixed (GPU) | names55 fixed (CPU) | False edits names55 | Edits on 120 human-reference clips | Edits on 20 personal negatives |
|---|---|---|---|---|---|
| Q0 | 0/25 | 0/26 | - | - | - |
| Q1, official DLL (exact spoken forms only) | 15/25 | not run | 0 | 0 | 0 |
| **Q1, B3 (bias + spoken forms)** | **21/25** | **20/26** | **0** | **0** | **1 (a correct fix)** |

The rows above use the manifest pieces. The edit tally groups neg140 into
120 human-reference clips and 20 personal negatives, while the set description
accounts for 100 clips with human references and 40 personal clips. The
private manifest is needed to reconcile those groups.

Through the app's own segmentation (whole clips, `segment_all`) on the GPU:

- names55: 19 edits, 17/20 labelled misspellings fixed, 0 false edits.
- neg140: 1 edit, the same correct fix.

The first pass differs between the two segmentations, so the edit sets differ a little.

- **Mixed EN/RU:** Cyrillic text is never replaced. FLEURS-ru and all 20 switch clips have no edit, so
  their error rates are unchanged.
- The reviewer inferred term labels and judged edits from context. The
  personal clips have no human reference transcripts.

## Cost and profiling

- The extra decode is a full run of the segment (encoder and decoder). It ran on 53 % of the
  names55 audio and 12 % of the ordinary neg140 audio.
- RTX 3060 desktop, segment wall time through the worker:

  | Set | Device | Without list | With list |
  |---|---|---|---|
  | names55 | Vulkan | 36.4 s | 56.6 s |
  | neg140 | Vulkan | 20.2 s | 21.9 s |
  | names55 | CPU | 165.2 s | 260.9 s |

- A decode-only second pass from the first pass's encoder output would remove the encoder cost.
  It needs a native API addition. It is not built.
- Set `VOCLAUDE_WORKER_PROFILE=1` for JSON timing records in the worker's
  stderr. The flag leaves output identical on the evaluated Vulkan sets.

| Record | Timing fields (ms) |
|---|---|
| `worker_preload` | `ms` |
| `worker_segment` | `read_ms`, `engine_ms` |
| `parakeet_segment` | `first_ms`, `mel_ms`, `encode_ms`, `decode_ms`, `russian_ms`, `phrase_ms` |
| `worker_file` | `engine_ms` |

A `parakeet_segment` record precedes its `worker_segment` record and can
be absent for short or rejected inputs. See [the emitter](../../../src/profile.rs).
The 0.6.0 rebuild reproduced the evaluated results on all 296 Vulkan pieces
and 195 whole clips with and without phrases. With an empty list, it matched
the official DLL's output on those Vulkan sets.
