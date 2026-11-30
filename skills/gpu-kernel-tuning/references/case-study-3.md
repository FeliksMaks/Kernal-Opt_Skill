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
