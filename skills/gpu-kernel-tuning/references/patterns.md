# Patterns

## a. Batched loads in a kernel that waits

Recognise: one launch takes over about three times bytes / bandwidth + launch cost; the loop loads, uses, loads, uses. The same
holds for a product, a norm, a mix of several rows, a gather: load first, then use in the old order.

```c
// before: one load in flight per lane and step (32 lanes; K = 2304, so 72 steps)
for (int i = lane; i < K; i += 32) a += h2f(w[i]) * x[i];
```
```c
// after: kB loads in flight, summed in the same order - the same bits
constexpr int kB = 24;                       // 72 steps = 3 batches
int i = lane;
for (; i + 32 * (kB - 1) < K; i += 32 * kB) {   // full batches only
    uint16_t wv[kB]; float xv[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) wv[b] = w[i + 32 * b], xv[b] = x[i + 32 * b];
#pragma unroll
    for (int b = 0; b < kB; ++b) a += h2f(wv[b]) * xv[b];
}
for (; i < K; i += 32) a += h2f(w[i]) * x[i];   // the rest, as before
```

- Exact only if every lane keeps its own accumulator and its order of terms, and the last reduction is unchanged.
- Two separate, fully unrolled loops. In one loop the compiler goes back to a load per step.
- Tail: never load past the end. Never pad with `0 * x`: it is NaN for inf or NaN.
- Try kB = 8, 16, 24 and keep the fastest. More registers lower occupancy.
- Neutral or slower in kernels that stream (experts, head).

## b. One prompt launch per layer

Recognise: the prompt launches a kernel per expert and layer, and the GPU idles between them.
Make a list of (expert, rows) tiles and launch one kernel over all of them. Each block decodes its weight tile to FP16 in
LDS and multiplies it with its rows on the matrix cores. Tiles of 128 rows by 256 weight rows did best on RDNA 3. A tile
needs several rows to pay for its decode, and at short prompts an expert has few.

## c. Odd formats in the same tiles

Recognise: profile by layer, not only by kernel. Four visits of 48 were 40% of the expert time at 511 tokens, because their
formats went expert by expert. Make the tile's decode a template on the weight type and leave the product alone.

## d. No copies between kernels

Recognise: gather, pack, unpack and concat kernels around the products.
Pass the index to the consumer (`row = idx[r]`), and an output pointer and stride for each part. Exact by construction.
A table that one kernel writes and the next reads (a positional bias of tokens x heads x distances, hundreds of MB) can
often be computed where it is used, in the same order of operations: exact. That trades memory traffic for arithmetic, so
it pays where the kernel waits for memory (an iGPU: +11-14%) and can lose where it does not (a discrete card: -6%). Make
the choice per GPU.

## e. Warm-up at load

Recognise: the first prompt of a process is much slower than the second. One big kernel's first launch took 55 ms.
At load: allocate at full size, run a dummy prompt and two single tokens through the normal code, then zero every recurrent
state and counter they touched. Check that the first prompt's ids are unchanged.

## f. Fusing launches

Recognise: host queueing is a large part of the token, and pairs of kernels always follow each other.
Inside one dispatch a consumer can wait for its producers on a counter in memory only if blocks start in order on this GPU.
Bound the wait and write NaN when it runs out, so that a wrong assumption shows at once and cannot hang.

## g. Prompt attention

One lane a query; keys as a matrix tile; the positional bias computed in the kernel, not read from a table. Not exact: it
needs the gate and a KL comparison (SKILL.md, step 5). It gained 13% on an iGPU and nothing on a discrete card.

## h. Low-precision formats into the matrix cores

Recognise: a narrow format (FP8, a 4-bit code) is converted value by value before a matrix instruction, or a whole path
still runs an older kernel only because its cache or weights are in that format.
Move the bits instead of converting: E4M3 bits shifted into an FP16 word give the exact value divided by 256, subnormals
included (`((x & 0x7F) << 7) | ((x & 0x80) << 8)`, two values per 32-bit word). Fold the factor into a scale that is
applied anyway (the logit scale, the output scale). A first version that called a per-value conversion was 25% slower than
the old kernel; the bit move made it 7-10% faster. Check that the format never holds NaN or infinity before you rely on it.

## j. A compiled kernel for every weight format the token path meets

Recognise: a new file (another quant of the same model) is much slower than the old one, and a side-by-side profile
shows the time in groups whose kernels pick the weight type at run time. Look for a `switch` or `if` chain on the type
that lists the old file's formats only: the others fall to a general path that decodes value by value, with more
registers and no batching.
Add the new formats to the compile-time list (a template argument, one kernel per type) and give each a sub-block dot
in the shape of the existing ones. Exact when the dot sums in the same order as the general path; compare the ids.
Here: IQ3_XXS and IQ4_NL experts, 82 -> 103 tok/s, the same ids.

## k. Requantize odd dense formats at load

Recognise: the dense weights of the new file are a mix of formats (K-quants of several widths, BF16) and the fused fast
path takes one format only, so a fused projection is split into segments, one launch each.
Convert them to that format once at load (here Q8_0 with ggml's `quantize_row_q8_0`: amax / 127 a block of 32, FP16
scale, round to nearest) and put the parts back into one matrix. Not exact: the values move by up to half a step of the
8-bit grid (well under the 3-6 bit file's own error), so gate it, keep a switch that loads the file as it is, and make it
the default only for the files it was gated on. It costs load time (single-threaded on the host: +9 s here).
Here: 65 -> 82 tok/s, reference agreement unchanged within near ties.

## l. Stream joins inside a graph

Recognise: the per-kernel times (sync floor subtracted) add up to much less than the graph's time for the same work,
and the code records an event on one stream and waits on it from another (side work such as a shared expert or a copy
overlapped with the main chain). Inside a CUDA / HIP graph each such join is a dependency the runtime must resolve; on
Windows HIP it cost ~6 ms a token for 40 joins (Ling, `case-study-2.md`).
Run the side work on the main stream when it is small (the overlap was worth less than the join), keep the order of
operations, and check the ids: exact. Check every path that builds a graph - single-token and speculative verify
windows each had their own copy.

## m. Check the weight-type histogram of every new file

Recognise: a new GGUF of a model the engine already runs (another quantizer, a fine-tune) is slower than the file you
tuned on, though it is no larger and fits. Sum the bytes per tensor kind and weight type for both files: quantizers
choose different types for the same tensors (here one used NVFP4 experts, the other IQ4_XS / IQ4_NL). A type that has
no compiled token kernel falls back to the run-time type path.
Add the type to the compiled set (pattern j), reusing the sub-block dot the engine already has, gate it on the new file
and re-measure the old file to show it did not move. Here: 99 -> 104 tok/s, the gate unchanged.

## n. Split layers by capacity, with a reserve that grows with context

Recognise: a model "fits" on two GPUs, yet one placement is much slower than the next (here 15 layers on the eGPU
48 tok/s, 16 layers 33 tok/s) or the engine moves experts to system RAM or disk at long contexts. On Windows the
driver pages an over-full card to system memory without an error. A split by free-VRAM ratio ignores layer size, so a
smaller quant gets no more layers on the fast card.
Give each smaller GPU floor((free - reserve) / layer bytes) layers and the largest GPU the rest; take layer bytes
from the file. The reserve holds the KV cache and prompt buffers, so size it from the context, not as a constant: a
4.4 GiB reserve that was right at 8K spilled 1 GB to disk at 64K.

## o. Read a large F32 tensor in BF16 on the token path

Recognise: an F32 tensor read every token (a MoE router: 5 MB a layer, ~200 MB a token) next to quantized weights.
Keep the F32 copy for the prompt path and give the token path a BF16 copy (round to nearest even). Not exact: gate it,
and make the gate see the change (pattern p). Here: +1.8% decode, the gate at parity.

## p. Make the gate exercise the path you changed

A teacher-forced gate that scores the prompt path cannot see a change made only on the token path; it passes
trivially. Either score the token path (forced decode), or add a mode that applies the same change to the prompt path
for the gate run only.

## q. Speculative verify batch falls off a GEMM tile cliff

Recognise: short draft lengths are fine, but a server with n_max >= 9 is much slower than n_max 7-8 (here 55 tok/s at n_max 9-12 vs 76 at n_max 7). The verify step runs a batched matmul with N = draft length + 1 columns; if the quant's tile has a minimum width of 32 columns, every N in 9..31 pads to 32 with mostly empty work.
Add a narrow tile (16x16 for N <= 16, 64x32 for 17 <= N <= 32) to the kernel dispatch, keeping the shared-memory eligibility check, and gate it with `test-backend-ops` over the quant plus a greedy MD5 of a speculative run against the plain run. Re-sweep the draft length after the tile lands: it moved from 7 to 12 (+19-24%) once batches 9-16 were cheap. Check the same way for every weight type the verify batch uses.

## r. A verify-cap or draft-width cut is a workload trade-off, not a universal speedup

Recognise: a patch truncates speculative verification (cap = N proposals + anchor) or shortens the draft block because the verify kernel is inefficient at full width (e.g. an RDNA3 WMMA few-column kernel using eight columns). Measure code, prose and technical prompts separately, and report visible vs effective (wall-clock) tokens/s.
On RX 7900 XT: `GLIMMER_VERIFY_CAP=7` with `draft-dflash2` n_max 15 lost on Vulkan (79.7 -> 57.4 tok/s AtomicChat; 76.2 -> 69.1 Unsloth) and lost on AtomicChat ROCm (83.5 -> 78.5), while on Unsloth ROCm it lifted 83.0 -> 87.8 but only tied the existing `draft-dflash` n11 (87.1). Chat prompts: dflash2 n15 on AtomicChat gave code 127.3 visible / 108.1 effective vs 101.3 / 90.3 for width 4, but story 33.8 vs 48.5 and tech 53.2 vs 70.2. A 134.8 tok/s headline was that code cell on another GPU; the existing config already reached 129.3 / 107.8 there. Gate every cap with greedy hash parity and keep it opt-in unless the target workload is the one that gains.

## When a smaller format does not help

Compute bytes per token / bandwidth first. If the token time is several times that, decode is bound by per-step cost
(sequential layers, small kernels, launches) and a smaller quant will not be faster; it only helps where the larger file
does not fit in VRAM. Tell the user before they expect a speed-up from a smaller file.

## CUDA

The same patterns map as follows: WMMA intrinsics -> `nvcuda::wmma`; LDS -> shared memory; wave32 -> warp of 32; `sudot4` -> `__dp4a`. Measure launch cost
and latency again: they decide which patterns pay.

## Multi-arena Vulkan shader-path trap

When a Vulkan engine maintains both single-arena (`build/*.spv`) and split weight/workspace (`build/workspace/*.spv`) pipelines, confirm at runtime which directory is loaded before running an A/B. Replacing `build/*.spv` while the engine loads `build/workspace/*.spv` silently benchmarks the unchanged shader and produces zero-delta noise. Always regenerate workspace-split SPIR-V binaries and validate them with `spirv-val` before benchmarking.

## Coalescing redundant packed-quant loads in GLSL (`Q4_K`/`Q5_K`/`Q6_K`)

Check inner quant loops for repeated reads of the same packed 32-bit word:
- `Q4_K`: load each packed nibble word once and unpack both low and high nibbles (`8 -> 4` loads/block).
- `Q5_K`: hoist the high-bit plane word once and reuse across all 8 groups (`16 -> 5` loads/block).
- `Q6_K`: load `ql` and `qh` words once per pair and read the 2 signed 8-bit scales from one half-word (`16 -> 6` loads/block).
Combined with LDS codebook broadcast (`shared uint lds_grid[...]`) for IQ3/IQ2 grid formats in `build/workspace/` verification shaders, this measurably cuts 8-row speculative verify latency on RDNA 3 (e.g., `verify_down` `-13.1%`, total `width 8` `-0.22 ms`).

## Audit secondary-card architecture gates (`gfx1101` vs `gfx1100`)

Multi-GPU engines often check only the flagship target string (e.g., `gfx1100`) or unified-memory part (`gfx1151`) when enabling Wave32 `WMMA`, `sudot4`, fused hyper-connection, and fast output-head kernels. Secondary cards of the exact same ISA (e.g., `gfx1101`) silently fall back to generic paths. Enabling `gfx1101` in those checks on a heterogeneous dual-GPU split (with exact token-parity verification) delivered `+23.7%` plain decode and `+43.9%–65.0%` `PP4K` prefill with zero kernel rewrites.

## Fused 4-kernel MoE + multi-token exact-FP32 rotated dense linears

For rotated-quant (`FWHT-128` + `FITQ 2.0`) MoE layers:
1. Collapse intermediate BF16 round-trips into 4 kernels: `prep_fwht_q8`, fused `W1 + FWHT-128 + osigns + omask + clamped_relu2 + isigns + FWHT-128 + Q8` inside CTA LDS/regs, high-CTA `sudot4` `W2`, and `fwht_wsum_bf16`. This cut cold standalone `fq3` MoE time `2.90×` on `gfx1100` (`74.3%` peak on `W2`) and `1.34×` on `gfx1101` (`74.6%` peak on `W2`).
2. For multi-token verify (`M=1..4`) on rotated dense linears (`fq6`), read each matrix once across all `M` tokens, keep exact FP32 `fmaf` accumulation (avoiding Q8 drift that drops speculative accept rate), use `16..32` rows/CTA on narrow `N=256..4096` matrices to saturate CUs, and fuse `FWHT-128 + sign_out` on wide `lm_head`. This beat single-token loops at every draft depth (`+6%` to `+20%` at `k=1..3`).

## Graph-capture lessons on multi-GPU HIP

- **Dynamic position pointers under `MTP_GRAPH`:** When unlocking CUDA-style MTP graph capture on HIP, also unlock every dynamic `mtp_pos_ptr` override — otherwise RoPE freezes at round 1 and speculative acceptance collapses even though kernels replay without errors.
- **Avoid 40 tiny per-layer sub-graphs on dual-GPU overlapped pipelines:** Replacing a full-token graph (blocked by `hipStreamSynchronize` or peer events) with 40 separate per-layer `hipGraphLaunch` calls worked after adding 1-call warmup for lazy scratch allocations, but regressed end-to-end decode (`-3.5%` to `-6.7%`) and broke CPU/GPU overlap timing. Keep CPU/GPU handoffs outside a single large capture or leave the overlapped path ungraphed.
- **Watch serial `O(N^2)` LDS dedup and VGPR spikes:** Deduplicating routed experts across verify rows on `thread==0` with `1/8` the workgroups and `float acc[8]` regressed `verify_down` from `1.49 ms` to `3.48 ms`; keep high workgroup counts and low live `QuantBlock` counts, or use a precomputed parallel plan mask.

## Stream IQ codebook chunks in `int32` and hoist scales to break VGPR walls

Recognise: fused IQ-quant MoE kernels (`IQ1_S`, `IQ2_XXS`, `IQ1_M`, `IQ2_S`, `IQ2_XS`) that unpack full sub-blocks into live register arrays before accumulating hit `197–247 VGPRs` (`5–7 waves/SIMD` on RDNA 3). Refactoring to `STREAM_G` — keeping only `int32 isum[RPT][NE]` across the 4 codebook chunks and hoisting `bias` and `ds = h2f(d) * 0.125f * s` outside the `i=0..NE-1` expert loop — slashes register pressure to `146–152 VGPRs` (`9 waves/SIMD`), yielding `1.21×–1.63×` speedups across all 5 IQ formats on both `gfx1100` and `gfx1101` (`rel_l2 = 0..1.7e-7`).

## Inline `IQ2_XXS` signs instead of large LUTs; use 2 KiB LDS only for uniform full groups

Recognise: a `16.7 MB` `signed_grid` LUT for `IQ2_XXS` thrashes cache and runs `2×–3.4×` slower than inline branchless `sgn4` bit-ops on RDNA 3 (`LUT=false`). A `2 KiB` LDS `sgrid` table drops VGPRs (`170 → 115`) and wins uniform full verify groups (`e=6`, `1.34×–1.48×`), while zero-LDS wins mixed/partial expert groups (`e=0,1,3`).

## Pass direct `__restrict__` pointers instead of large pass-by-value job structs (AMD Clang 24)

Recognise: passing a large `struct Jobs { MvJob j[16]; }` (`~1.3 KB`) by value into a dense `Q5_K` GEMV kernel with `if (c < ncol)` destroys scalar/alias invariants in AMD Clang 24 and costs `+35%` to `+58%` latency. Switching to direct `__restrict__` pointer arguments with `uint4` loads (`mv_q5k_*_1j`) restores `SMEM`/vectorized loads and delivers `1.20×–1.49×` speedups (`rel_l2 = 0.00` at `c=6`).

## Extend speculative drafter tails with a zero-DRAM BP-DAG branch predictor

Recognise: when a neural drafter (e.g., DSpark) stops at position 5 on predictable code/types tokens while the target verify batch still has spare slots, appending high-confidence predictions from a tiny mmap'd token-primitive BP-DAG (`~12 MB` CPU-side, `0 MiB` VRAM) can extend verified chains through positions `6–8` (`75–100%` acceptance on positions 6–8 measured, lifting peak throughput `1.13×–1.31×` with identical greedy output hashes). Count accepted *extension* tokens separately from the base drafter's accepted tokens when reporting predictor hit rates.
