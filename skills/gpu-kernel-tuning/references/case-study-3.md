# Case study 3: speculative decoding on a MoE (Inkling-2-Mini, RX 7900 XT, one day)

The model: 24 layers (12 of them run three times a token: 48 layer visits), 128 experts, 8 a token. Files: a GSQ-RCO
IQ3_S GGUF (grid-quant experts) and unsloth's UD (NVFP4 experts). Drafters: DFlash2 (a 5-layer block drafter with a
candidate selector) and DSpark. These numbers show what kind of step paid, not what another model will get.

## Starting point

- Plain decode ~100 tok/s (GSQ) and ~107-109 (UD). DFlash2 drafting accepted ~3 tokens a window but ran at 71-85 tok/s:
  slower than plain. A window of ~4 tokens cost ~30-36 ms against ~11 ms a token.
- First (wrong) conclusion: 4 tokens pick ~29 of 128 experts, ~2.2x a token's bytes, so drafting could gain at most
  ~+7%. Another engine (Nib, built from source on the same PC) then verified 3.6 tokens in 17.5 ms (1.7x a token) and
  drafted at 154 tok/s with the same file and drafters. The engine was latency-bound, not bandwidth-bound; the window
  could be made much cheaper.

## What paid (GSQ, 7900 XT)

| Step | Window (ms) | Note |
|---|---:|---|
| baseline | 36 | grouped experts decoded every weight again for every token |
| decode once per sub-block, int8 dots | 25 | weights decoded once, `v_dot4` per token |
| inputs quantized once a layer (not per block) | 21 | the blocks no longer re-quantized and synced |
| exact multi-row projections, token attention per row | ~20 | output now equal to plain greedy |

Then drafting: cut at the first draft below 0.8 confidence; the drafter's attention split over keys (7 -> 3.8 ms on a
long context); its small context writes on a BF16 GEMV. Result (DFlash2, 7900 XT, 3 rounds): code +14..16%, prose
+20..24%, edits about break-even, drafted output identical to plain greedy everywhere.

## A second file of the same model: unsloth's UD (NVFP4 experts)

The same window work helped it much less. Its experts are ~4.6 MB each against ~3 MB in GSQ-RCO, so a window of ~4
tokens reads about 50% more expert bytes; the window's NVFP4 experts on the token path's own arithmetic (packed limb
inputs made once a layer, each sub-block's codes converted once for its tokens) took them only 14.1 -> 12.8 ms, ~68%
of the memory floor, and the window stayed ~27-31 ms. Its dense layers mix formats (some Q6_K / Q5_K parts that the
exact multi-row Q8 path does not cover) and its head is Q6_K, so drafted output still departed from plain on one of
three prompts until each of those had an exact path. Drafting on it: about break-even on the 7900 XT, +5% on code and
-10% on prose on the 8060S. Lesson: the same model in a file with larger experts can make drafting pay much less;
measure per file, and say which file a drafting speed-up was measured with.

## Both GPUs (DFlash2, GSQ-RCO, 3 rounds, drafted == plain everywhere)

| | RX 7900 XT plain -> drafted | Radeon 8060S plain -> drafted |
|---|---|---|
| code | ~100 -> 114-127 | ~43 -> 60-62 (+38..43%) |
| prose | ~102 -> 123-127 | ~44 -> 56-57 (+26..31%) |
| edits | ~96 -> 93-98 | ~42 -> 45-48 (+8..14%) |

The iGPU gains more: its plain tokens are bandwidth-bound and slow (~20-26 ms), so a window costs relatively less.

## Dead ends

- A grouped NVFP4 packed-dot kernel for UD's window: slower (33.6 vs 30.0 ms).
- An F32 decode-once kernel: exact, but arithmetic-bound (31 ms vs 21 ms for int8).
- Grid tables in shared memory: no gain once the kernels were split (pattern r).
- Prompt-lookup drafting (copy from context): a per-token overhead even without a match.
- Fusing the existing small launches: no gain; the "launch gaps" came from a cache-fooled duplication profile.

## Mistakes worth not repeating

- A build that defaulted to Debug looked like a 40x kernel regression.
- An optional path added as a runtime flag slowed plain decode 7%; a later "+5%" was only its recovery.
- A gain measured while another agent compiled and ran on the same PC did not hold on a quiet machine.
- A fast path sized for the window (8 rows) ran on prompt chunks too: the first token was wrong.
- The bytes-only ceiling (see above). Measure a working competitor before declaring a limit.

## Later the same week (quick A/B runs, 128-256 tokens)

- UD file: layers 20-23's Q5_K / Q4_K / Q5_0 experts rewritten with wide loads (pattern v): +2% on both GPUs, released.
- Fusion bound ~1 us a launch (pattern x); router-into-expert-kernel fusion and combine fusion: no gain.
- Long context: FP8 KV +4-5% at 32K; more attention splits slower (pattern y).
- Drafting at 32K slower than plain (pattern z). Draft confidence cut 0.8 stayed best (0.4-0.95 tried).
- Busy machines: two rechecks swung 64-113 tok/s while another GPU job and its CPU-side checks ran; the third, on a
  quiet PC, showed the "+3%" was +0.5-1%. Re-measure on a quiet machine before you call a small gain.

