# Case study 4: long-context decode on a hybrid MLA MoE over two GPUs (Ling-3.2-air, one day)

The model: 42 layers, 35 linear-attention (KDA) and 7 MLA (latent attention, 32 heads, a 512 + 64 latent row a token),
routed experts, MTP drafting. The machine: a Radeon 8060S (iGPU, unified memory, ~250 GB/s) and an RX 7900 XT over
USB4 (~800 GB/s), layers 0-30 on the iGPU and 31-41 on the eGPU, all experts in VRAM. Engine: a HIP port of
Project Maya's Ling engine. These numbers show what kind of step paid, not what another model will get.

## Where long context went

A per-part decode profile (a sync per part) at 512 and 16K tokens: KDA 10.8 / 10.8 ms, MoE 9.0 / 8.9 ms, MLA
1.6 / 4.2 ms. Only MLA grew. A sync timer around the MLA call: 0.10 -> 0.61 ms a call, on both GPUs (so not the eGPU's
memory). GPU events inside: the attention kernel 0.55 ms, the combine ~0. Split counts x1, x4, x8 and an opt-in
matrix-core kernel all gave the same time. Two reasons, found in that order:

1. On HIP the call fell back to a scalar kernel, limited by LDS traffic (patterns.md aa), which is why splits did not
   matter.
2. The opt-in matrix-core kernel never ran: its launcher was compiled out on the host (a device-pass-only macro), so
   every A/B of it measured the fallback. Once fixed it gave 0.38 ms a call.

## What paid

| Step | 16K MLA call | Decode 16K (off / drafting) | Decode 512 (off / drafting) | Ids |
|---|---:|---|---|---|
| baseline (scalar MLA, DMA hand-off) | 0.61 ms | 39.3 / 45.5 | 45.5 / 63.5 | - |
| new matrix-core MLA decode (patterns.md aa) | 0.34 ms | 42.2 / 49.9 | 45.1-45.9 / 63.7 | same |
| hand-off by copy kernels (patterns.md ab) | | 43.0 / 50.8 | 46.7 / 65.1 | same |
| PCIe link power saving off (Windows power plan) | | | +0.9% drafting off, noise with drafting | same |

## What did not pay

- More splits for the scalar kernel (x4, x8), and 16 / 32 instead of 128 for the new one (equal or slower in real
  decode; 32 looked 12% faster under the sync timer and changed the ids).
- Live-length splits (at least 4 tiles a block) with their own combine, the next tile's latents prefetched into
  registers, paired transpose writes: no gain at 512 or 16K, and other ids at 512.
- Profiling by subtraction (patterns.md ac) at 16K: the score loop ~0.08 ms of 0.38, P.V ~0.02, all parts off
  0.17 ms. The rest is spread over the tile loop; no single part is worth a rewrite.

## Mistakes worth repeating as rules

- An opt-in kernel that "made no difference" had never run. Check that the path is taken.
- A "skip the hand-off" bound of +21% was the two GPUs overlapping once the wait was gone; keeping the wait and
  dropping the data gave the real +4% bound.
- A split count chosen under a sync timer did not hold in real decode.
- The build failed with "permission denied" on the exe: a benchmark from an earlier A/B was still running it. Wait
  for every run before rebuilding.

## Second round: bytes, not kernels

- The ceiling: ~4.3 GB a token (KDA projections ~68 MB a layer in Q8_0, 8 experts ~21 MB, shared + router ~9 MB),
  ~2.9 GB of it on the 8060S: ~13 ms at spec bandwidth, ~16 ms realistic, against 21 ms measured (47 tok/s).
- Requantising the KDA projections at load (patterns.md ad): Q6_K +13% with an equal gate, now the default.
- INT8 MLA cache: no decode gain; +3% with drafting at 16K only because the FP16 cache had pushed a few experts to SSD.
- Expert skipping by weight: +0-5%, not kept.

## Third round: where nothing was left

- Empty launches in the graph: ~1.2 us each, so fusing the router, top-k and plan kernels would save ~0.5%.
- Every expert slot pointed at the top expert (patterns.md ae): 51.6 -> 56.8 tok/s, ~1.1 ms of expert reads a token.
  The expert kernels already stream near the bandwidth; no port.
- Per-kernel GPU events with the graph off made the router and top-k look like 3.4 ms; run twice in the graph they
  cost at most ~0.5 ms each (patterns.md q caveat). KDA's own kernels ~1.4 ms; the rest is weight reads.
- Verdict: the iGPU path is near its bandwidth; the remaining levers are fewer bytes (a quality trade) or the split.
