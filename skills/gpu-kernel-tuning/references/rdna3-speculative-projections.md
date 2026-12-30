# RDNA 3 speculative projection checks

Use this procedure when comparing an optimized verifier or a new draft engine. The worked example uses Qwen4-35B-A3B. The [v1.4.0 sources and test harnesses](https://github.com/FeliksMaks/RDNA-Engine-Lab/tree/v1.4.0/engines/qwen4-35b-a3b) include separate Vulkan and HIP implementations.

## Isolate the target first

1. Save prompt IDs, stop conditions, sampling options, prefill chunk size, context capacity and snapshot policy. Warm the process separately. Request cold prompts and check that the reused count is zero.
2. Run plain greedy decoding, then enable feature capture with speculative width one. Compare all output IDs. At the first discrepancy, hold placement fixed and compare prefill boundaries, final prompt logits and fusion decisions. Turning off prompt snapshots changed IDs on this target even with drafting disabled.
3. Identify the value the drafter actually needs. In Maya, the five mixed features come from the attention mixer output at block inputs 20, 24, 28, 32 and 36. The checkpoint lists the preceding block IDs. Residual taps require a materialized boundary. Mixed taps can retain the next normalization fusion because they read the later mixer output. Preserve the target's normal fusion decisions and retest with speculation off.
4. Only pass committed history into the draft KV update. Exercise rollback, partial accepts, fresh requests and window rollover. Compare every output ID with the plain run at each width. A passing greedy sample gives no guarantee for stochastic sampling.

## Tune the draft separately

Budget for target weights, expert residency, KV, snapshots, feature buffers, draft weights, the output head, scratch and any duplicate packed weights. Test a real first request after loading. The target alone fit a 28/12 layer split on a 20 GiB and 16 GiB pair. Adding the drafter to the first card exhausted memory. A 26/14 split kept both stages resident. Measure both placements.

For small draft batches, try one Wave32 per output row. Quantize groups of 128 values with a shared signed scale. Load four packed words per lane and issue four signed dot4 operations. Reuse weights across tokens and the same quantized activation across Q/K/V or gate/up. Preserve a large-batch path for context ingestion. Quantizing the drafter changes its proposals. Keep the verifier at its original precision.

Benchmark several proposal widths and vocabulary caps. Record accepted and offered tokens, elapsed proposal time, prompt time and end-to-end decode. On this code workload, shrinking the draft vocabulary from 65,536 to 32,768 reduced acceptance and cost throughput. Keep vocabulary pruning confined to the drafter.

In three repeated runs per mode on an RX 7900 XT and RX 7800 XT, the median of mean proposal times fell from 5.22 to 2.64 ms. Generation rose from 129.48 to 146.28 tok/s for code, 108.71 to 125.40 for prose and 137.56 to 152.60 after a 4,096-token prompt. Existing MTP plus lookup still won all three. Keep the fastest verified mode as the deployment baseline.

## Isolate a Vulkan projection change

- Inspect tensor types per projection. SC117 includes IQ4_XS projections inside an IQ3_XXS checkpoint. Restrict dispatch to the tested format pair. Check the actual workspace shader path and validate both original and workspace SPIR-V.
- For nonlinear four-bit levels, try a 256-entry table of two signed levels per byte, 16 bits apart. Interleave adjacent entries to feed packed dot instructions. Retain the scale, reduction order and residual path.
- Profile isolated dispatches and full verification time separately. One width-8 QKV/gate dispatch fell about 30%, while verification improved 1.74%. Overlapping dispatch timings cannot be summed as wall time.
- Record the baseline's adaptive widths per prompt and replay the same choices on both builds. Abort if the sequence ends early, requests an invalid width or leaves unused choices. Check accepted lengths, next-step logits and generated IDs. Also repeat live adaptation independently. In this example the controlled gain was 1.57–2.59%. A live story changed across baseline runs, so live output differences alone could not diagnose the kernel.
- Track failures already present in the baseline. The existing batched implementation failed a scalar comparison at width 2, keep 1. The comparison here establishes agreement with that batched path only.
