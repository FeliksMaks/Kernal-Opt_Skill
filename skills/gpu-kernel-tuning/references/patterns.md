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
