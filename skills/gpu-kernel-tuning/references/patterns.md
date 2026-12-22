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

## q. Time stages with GPU timestamps, not syncs or duplicates

Recognise: a profile that syncs after every stage makes small kernels look slow (each sync costs ~5-15 us, times
hundreds of stages), and "launch a group twice" understates memory-bound groups because the second copy reads from
the cache (a 7900 XT has 80 MB of Infinity Cache: a layer's weights fit). Both led to wrong conclusions here (a "4 ms
of launch gaps" that fusing did not remove).
Do: record an event at each stage boundary on the stream, read all elapsed times once at the end of the step, graph
off. The GPU's own time per stage, no syncs between stages. Ids unchanged, so leave it in behind a switch.
Caveat (HIP on Windows): with the graph off, the events also count the gaps while the host launches the next kernel,
so a chain of tiny kernels still looks slow (Ling-3.2-air: router 2.3 ms and top-k 1.1 ms a token by events; run twice
inside the graph, each cost at most ~0.5 ms). Trust events for the large kernels; confirm small ones in the graph
(pattern w, or empty launches, pattern x).

## r. Compile-time variants of a hot kernel, not runtime flags

Recognise: you added an optional path (int8 dots, a table in shared memory) to a templated hot kernel as a `bool`
argument. Even when off, the extra branch and registers lowered occupancy: plain decode lost 7% here, and a later
"+5%" from the new path was only a recovery of that loss.
Do: make the option a template parameter (`MODE`), launch the variant chosen at run time; the default variant then
compiles exactly as before. A/B the default against the previous build, not only on against off.

## s. A verify window that costs ~2 tokens, not ~4 (speculative decoding on a MoE)

Recognise: drafting is slower than plain decoding although drafts are accepted. Profile the verify window by stage
(pattern q). If experts dominate, check whether the window's grouped expert kernel decodes each weight again for
every token: grid quants (IQ2/IQ3/IQ1) are expensive to decode, so a 4-token window paid ~4x decode work.
Do, in this order, each measured and exact:
- Decode each weight sub-block once and dot it with every token of the group (int8: quantize the window's input rows
  once per layer into a buffer, not in every block; `v_dot4` per token). Here the window's experts went 22 -> ~10 ms.
- Dense projections: one pass over the weights for all T rows (T accumulators a lane, the token kernel's column
  order: bit-identical).
- Anything that differs from the token path breaks "drafted == plain". Find it by a switch that runs a stage row by
  row through the token kernels (exact by construction); flip stages one at a time. Here attention was the culprit,
  and running it row by row cost nothing measurable.
- Make the fast window path match the token path's arithmetic: if the token path is F32 and the window int8, they
  cannot agree; pick one arithmetic for both (here int8, gated, 0.6% slower plain, window 31 -> 21 ms).
The ceiling estimate "a window of T tokens reads ~(1 - (1 - k/E)^T) x E/k more expert bytes" is NOT the limit when
decode is latency-bound: another engine verified 3.6 tokens for 1.7x a token's time on the same card. Measure it.

## t. Adaptive drafting

- Cut the window at the first draft the drafter is unsure of (its own confidence; threshold 0.8 here): fewer rejected
  tokens verified. Then let the controller choose plain tokens when even that does not pay.
- The drafter's cost grows with context: its attention over a long sliding window must be split over keys (partial
  softmax per slice, then a merge), not one block per (head, row) walking all keys (7 -> 3.8 ms here).
- Small writes (the drafter's context for 2-5 accepted tokens): a BF16 GEMV, not hipBLAS - its launches cost more
  than such products.
Check every change with drafted == plain greedy on several prompt types (code, prose, edits); report per type.

## u. Size-limited fast paths in code the prompt path shares

A kernel launcher used by both the verify window (<= 8 tokens) and prompt chunks (2,048 tokens) got a fast path that
quantized only 8 input rows: the prompt then read garbage and the first token was wrong ("differ at 0"). Guard such a
path by the call's size, and allocate its buffers outside stream capture (no `cudaMalloc` while a graph is captured:
use a fixed `__device__` array or allocate at load).

## v. Find the minority layers: a few odd-type layers can cost far more than their share

Time the expert (or projection) step per layer visit (pattern q) and sort by type. In a mixed-quant file the last
layers used other types (Q5_K / Q4_K gate-up, Q5_0 down) than the bulk (NVFP4), went through the generic row dot, and
cost 0.33-0.37 ms a visit against 0.16 for the rest. Two loads patterns made them slow:
- K-quants with a warp walking a row's 256-value blocks one after the other, byte loads that wait on each other. A
  lane a 64-value sub-block pair instead (both nibbles of 32 code bytes, its high bits, the 12 scale bytes), all in
  16-byte loads issued together: 0.36 -> 0.31 ms.
- 22-byte Q5_0 blocks read as eleven 2-byte loads. Read the block's aligned dwords (6 for any 2-byte offset) and
  byte-align them in registers (`v_alignbyte`); keep the arithmetic and its order, so the result is the same to the bit:
  -> 0.29 ms. Together +2% decode on both GPUs, the same tokens, the gate unchanged.

## w. Measure what a stage costs where you may not skip it

On a GPU where skipping launches is forbidden (it wedged one), duplicate a stage instead and read the added time: a
lower bound (the second run hits the cache), but honest about latency. On a GPU where skipping is safe, removal gives
the full cost. Then compare each stage with its bytes / bandwidth: here the iGPU ran at ~78% of its floor (little to
gain) while the eGPU's remaining gap was a long chain of short kernels (48 layer visits x ~8 launches), not bytes.

## x. Bound what fusion can win before you fuse

Add a timing switch that launches N empty kernels at one point of the token graph and time N = 0, 1, 4. Here (RDNA 3,
HIP graph replay) 192 extra launches a token added ~0.2 ms: ~1 us a launch, so ~8 launches a layer visit cost at most
~0.4 ms of an 8.8 ms token (4-5%). Every fusion tried afterwards matched that bound or lost: the router folded into
the fused expert kernel (blocks spin waiting for the routing) was slower, the combine stage fused in was a tie, and
another engine on RDNA 4 reported ~0.1% from fusing more neighbours. Measure the bound; skip the rewrite when it is small.

## y. Long-context decode attention: count the KV bytes first

At 32K tokens the full-attention visits read ~1 GB of FP16 K/V a token (here ~2.1 ms of a token, 113.9 -> 92.2 tok/s
from 27 to 32K tokens). If the kernel already shares K/V across the query heads of a KV head (GQA) and its key splits
fill the GPU, more splits do not help (2x and 4x were slower and changed the sums); fewer bytes do: an FP8 cache took
32K decode 92 -> 97 tok/s (+4-5%). Also check the context setting itself: a larger KV cache can push weights out of
VRAM (64K context: 110 -> 30 tok/s on a 20 GB card).

## z. Speculative decoding loses at long context

Measure drafted against plain at the context lengths people use, not only on short prompts. Here (DFlash2, GSQ file):
4K 94.6 -> 96.0 (2.7 tokens a window), 32K 83.1 -> 77.8 (2.5): the verify window's attention grows with the cache and
the drafter's own context work too, so drafting should switch itself off above a measured threshold. Window size: 6
and 8 drafts were equal, 4 was 9% slower.

Small exact wins worth keeping: unroll a GEMV's block loop by 3 so three blocks' loads are in flight (the Q6_K output
head: +0.5-1%, same tokens); a full unroll (9) was slower.

## aa. Latent (MLA) decode attention on the matrix cores

MLA keeps one latent row per token (here 512 + 64 rope values) that every query head reads. A scalar kernel that walks
cells a lane at a time and keeps heads in groups re-reads the cache once per group and reads the query from LDS for
every dimension: its time is LDS traffic, so it grows with context and no split count changes it (Ling-3.2-air, 16K:
0.55 ms a call on an RX 7900 XT whatever the splits, combine ~0). On the matrix cores, a tile of 32 cells x 32 heads:

- the query once in FP16 (a tiny kernel; it stays in L1/L2), the A operand read per k-step;
- the 4 score blocks (2 head groups x 2 cell halves) spread over 8 waves by halves of k, keys read straight from the
  cache as B operands (32 B a lane a step), the two halves summed in LDS;
- the latents staged once transposed in LDS, so the P.V operand is one 32 B read (a column gather from a row-major
  tile costs 16 two-byte LDS reads a fragment - the older WMMA kernel's main cost, with every wave of a head group
  recomputing the same scores);
- the online softmax with one row a lane (lanes l and l+16 hold the same row), the rescale factor shuffled to the
  accumulator's row layout.

0.61 -> 0.34 ms a call at 16K, decode +7.4% (+10% with drafting), same ids. Still ~10x off the cache-read bound:
prefetching the next tile into registers, live-length splits and paired transpose writes gave nothing measurable.

## ab. A GPU hand-off without peer access: copy kernels, not two DMA copies

When the link between two GPUs fails a peer-copy check (USB4 eGPU here), a layer split hands the hidden state over
as device -> pinned host -> device: two DMA copies chained by events. For a decode step the data is tiny (a few KB),
but each DMA submission costs: dropping only the data while keeping the event dependency took decode 45.4 -> 47.4
tok/s, ~0.9 ms a token. Two small copy kernels through the same pinned buffer (the first GPU writes it, the second
reads it over the bus) instead: +2-3% decode with and without drafting (windows of up to 16 rows), same ids. Measure
the bound first with "dependency kept, data dropped": a plain skip also removes the wait between the GPUs, lets them
overlap and showed a false +21%.

## ac. Profile a kernel by subtraction when there is no profiler

Without a GPU profiler (HIP on Windows), add a profiling-only bitmask that switches off parts inside the kernel (the
score loop and its loads, the staging, the P.V products, the exponent), launch everything as usual, and time each mask
with a sync around the call. The drop per part is its cost; what is left with all parts off is launch, sync and loop
overhead. Then confirm any decision in real decode without the syncs: under the timer, 32 splits looked 12% faster than
128; in real decode they were equal (and changed the ids).

## ad. Count the bytes per token by tensor kind before tuning kernels

List every tensor kind with its type, size and how many layers read it per token (a few lines of Python over the
GGUF header). On Ling-3.2-air (512 experts, 8 used) the quantized experts were not the main cost: the linear-attention
layers' projections were stored as Q8_0 (~68 MB a layer, 35 layers) against ~21 MB of routed experts a layer, and they
were most of the slow GPU's time. Requantising only those projections as the model loads (dequantize Q8_0, then
ggml_quantize_chunk to a type the decode GEMVs already read, rows spread over CPU threads: +15-30 s of load):
Q6_K +12-13% decode with the gate equal to the original path (185/192 vs 184/192), Q5_K +18% (182/192), IQ4_NL +24%
(180/192). Decode speed followed the bytes almost exactly. Requantising every Q8_0 matrix broke the model (NaN routing):
some matrices are read as raw Q8_0 elsewhere - limit the change to the matrices whose only reader is the GEMV.

Skipping low-weight experts (an expert under t x the top weight takes the top expert's id and weight 0, so it adds
nothing and its reads hit cache) gave nothing at t = 0.1-0.2 and +3-5% at 0.3, where it already drops many experts:
not worth its quality cost when the experts are a small share of the bytes.

## ae. Bound the routed experts' share: point every slot at the top expert

To learn what reading the routed experts costs inside the real token graph, give the other slots the top expert's id
and weight 0 (output changes, timing only): their reads then hit the cache, and the speed-up is ~all of the experts'
memory traffic. On Ling-3.2-air (512 experts of ~2.6 MB, 8 a token) it was ~1.1 ms of a ~19 ms token, so a faster
expert kernel could win ~5% at most: a port of tuned expert kernels was not worth hours of work and a new gate.

## af. Speculative verify batch falls off a GEMM tile cliff

Recognise: short draft lengths are fine, but a server with n_max >= 9 is much slower than n_max 7-8 (here 55 tok/s at
n_max 9-12 vs 76 at n_max 7). The verify step runs a batched matmul with N = draft length + 1 columns; if the quant's
tile has a minimum width of 32 columns, every N in 9..31 pads to 32 with mostly empty work. On llama.cpp Vulkan the
cm1 int8 MMQ path only had 32x32 / 64x64 tiles.

Add a narrow tile (16x16 for N <= 16, 64x32 for 17 <= N <= 32) to the dispatch, keeping the shared-memory eligibility
check, and gate it with `test-backend-ops` over the quant plus a greedy MD5 of a speculative run against the plain
run. Re-sweep the draft length after the tile lands: it moved from 7 to 12 (+19-24%) once batches 9-16 were cheap.
Check every weight type the verify batch uses.

## ag. A verify-cap or draft-width cut is a workload trade-off, not a universal speedup

Recognise: a patch truncates speculative verification (cap = N proposals + anchor) or shortens the draft block because the verify kernel is inefficient at full width (e.g. an RDNA3 WMMA few-column kernel using eight columns). Measure code, prose and technical prompts separately, and report visible vs effective (wall-clock) tokens/s.
On RX 7900 XT: `GLIMMER_VERIFY_CAP=7` with `draft-dflash2` n_max 15 lost on Vulkan (79.7 -> 57.4 tok/s AtomicChat; 76.2 -> 69.1 Unsloth) and lost on AtomicChat ROCm (83.5 -> 78.5), while on Unsloth ROCm it lifted 83.0 -> 87.8 but only tied the existing `draft-dflash` n11 (87.1). Chat prompts: dflash2 n15 on AtomicChat gave code 127.3 visible / 108.1 effective vs 101.3 / 90.3 for width 4, but story 33.8 vs 48.5 and tech 53.2 vs 70.2. A 134.8 tok/s headline was that code cell on another GPU; the existing config already reached 129.3 / 107.8 there. Gate every cap with greedy hash parity and keep it opt-in unless the target workload is the one that gains.

## ah. Overlap independent weight loads before switching to dp4a

Recognise: a quantized Vulkan/HIP GEMV is memory-latency bound (not ALU bound). Replacing scalar/float dequantization with `dotPacked4x8EXT` / `dp4a` can *regress* latency and shift outputs, while issuing independent matrix loads (e.g., gate + up row structs) back-to-back before evaluating the first dot product hides memory latency cleanly and stays bit-exact. On AMD Windows Vulkan, `vkCmdWriteTimestamp` can overlap across dispatches, making single-kernel deltas misleading — always gate by total GPU time per token / wall wait plus output hash parity.

## ai. Do not assume Linux multi-stream overlap flags win on Windows WDDM

Recognise: side-branch stream overlaps (`SH_STREAM`, `SIDE_MIXER`) and async launch threads that win under Linux HSA user-mode queues can trigger WDDM submission barriers on Windows HIP, turning small theoretical overlaps into severe regressions (`-39%` to `-60%` measured on discrete RDNA 3). Always A/B test multi-stream and async-launch switches directly on the target OS driver — synchronous single-stream launch frequently wins on Windows.

## aj. Keep sliding-window KV higher precision with mixed speculative KV quant

Recognise: on hybrid full+sliding-window attention models running speculative DFlash decoding, dropping main KV from `q8_0` to `q4_0` while keeping sliding-window KV at `q8_0` (`--kv q4_0 --kv-swa q8_0 --suffix 0`) can cut memory traffic and lift code decode meaningfully (`+10–27%` measured) with minor greedy trajectory shift. Disabling suffix drafting when WMMA verify dominates avoids wasted short-branch rounds.

## ak. Check upstream `mmvq.cu` per-arch whitelists and half-warp short-K rows

Recognise: upstream `llama.cpp` `MMVQ_PARAMETERS_RDNA3_0` falls through to `nwarps=1, rows=1` for `Q4_K` and `IQ4_XS` (`prefetch_l2` is a no-op on HIP). Promoting `nwarps=8, rows=2` (`rows=4` regresses) gives clean exact-MD5 decode gains (`+4.6%` `Q4_K`, `+1.2%` `IQ4_XS`). Separately, for short-K (`nb=2`) `IQ3_S` MoE down projections, a 32-lane/row warp leaves 50% of lanes idle — switching to 16-lane half-warps with `RPT=2` (32 rows/block, 4x fewer 2 KB LDS codebook loads) improves utilization without hurting parity.

## When a smaller format does not help

Compute bytes per token / bandwidth first. If the token time is several times that, decode is bound by per-step cost
(sequential layers, small kernels, launches) and a smaller quant will not be faster; it only helps where the larger file
does not fit in VRAM. Tell the user before they expect a speed-up from a smaller file.

## CUDA

The same patterns map as follows: WMMA intrinsics -> `nvcuda::wmma`; LDS -> shared memory; wave32 -> warp of 32; `sudot4` -> `__dp4a`. Measure launch cost
and latency again: they decide which patterns pay.
