# Model survey, 2026-10-23

Voclaude uses Parakeet Ultra Q6_K (611 MB) through transcribe.cpp on Vulkan
or CPU. Qwen3-ASR remains available through Candle. This comparison used
transcribe.cpp 0.4.1 for Parakeet, an RTX 3060 for GPU runs and an i5-13600K
for CPU runs.

## Accuracy and throughput

Word error rate (percent) on FLEURS read speech, with 40 clips per language
and human references.

| Model | ru | en | de | fr | nl | Average |
|---|---:|---:|---:|---:|---:|---:|
| Parakeet Ultra Q8_0 | 5.1 | 4.7 | 4.7 | 5.3 | 7.5 | 5.5 |
| **Parakeet Ultra Q6_K** | 5.1 | 4.7 | 4.7 | 5.0 | 7.3 | 5.4 |
| Parakeet Ultra Q4_K_M | 4.8 | 5.1 | 4.5 | 5.3 | 7.5 | 5.5 |
| Qwen3-ASR-1.7B | 5.0 | 3.6 | 5.3 | 4.4 | 7.4 | 5.1 |
| Qwen3-ASR-0.6B | 11.4 | 4.1 | 7.3 | 8.1 | 14.2 | 9.0 |
| Cloud: Voxtral Small Transcribe 3 | 0.7 | 1.7 | 1.0 | 2.5 | 1.2 | 1.4 |
| Cloud: Gemini 4 Argon | 2.1 | 3.3 | 3.2 | 3.0 | 3.5 | 3.0 |
| Cloud: ElevenLabs Scribe v2 | 2.0 | 2.4 | 2.3 | 4.4 | 4.8 | 3.2 |

On a 58-minute Russian and English meeting with 170 segments, Parakeet
Q8/Q6/Q4 took 24–25 s on Vulkan (about 145× realtime) and 3.1/2.2/2.2 min on
CPU (18.5×/26×/26×). Qwen3-ASR-1.7B took 120 s on GPU (29×) and 23 min on CPU
(2.5×). Q6 matched Q8 on FLEURS within 0.1 percentage points on average,
ran at the same CPU speed as Q4 and used 129 MB less disk space than Q8.

A blind reading of 123 differing meeting segments favored Parakeet Q8 in
45 and Qwen3-ASR-1.7B in 24, with 54 ties or uncertain verdicts. The meeting
had no human reference. The FLEURS results describe read speech and do not
measure the cloud models' margin on unseen dictation.

## Language switching

On 20 synthetic English–Russian switch clips, whole-clip word error rates
were 48–50%. Pause-based splitting reduced them to 16–23%. Adding 250 ms of
padding at cut points in the experiment gave 13.1% for Ultra and 13.7% for
Qwen3-ASR-1.7B. Three clips had audio or reference mismatches, so the count
of clips that lost a language was unreliable.

Language-boundary splitting recovered a Russian passage that Qwen3-ASR-1.7B
translated into English. Language ID also misclassified accented English.
Voclaude uses pause-based segmentation. Parakeet defaults to 6–45 s
segments today. The meeting throughput above used the older 20–45 s settings.

The default `parakeet_recheck` retries low-confidence Latin words with
nearby context. It replaces the words when the new result is Cyrillic and
meets the confidence thresholds. On 3.4 hours of recordings and the switch
clips, 139 retries produced two replacements. One recovered the intended
phrase and one partially corrected a segment decoded in the wrong language.
Retries took 5% of probe GPU time. CPU cost and generalization to natural
switching need further measurement.

## Cleanup experiment

A separate test used 32 dictations and nine deliberately difficult inputs.
Spokenly cleanup-1 (0.6B Q8_0) had zero automatic guard flags, but manual
review found one changed Russian word. Median time was 115 ms on GPU and
0.53 s on CPU. Other tested models sometimes translated text or followed
instructions in the transcript. Voclaude currently ships basic formatting.
