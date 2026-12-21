# Native cache, draft and NPU checks

## Measure before changing the serving policy

Compare untouched follow-ups to the proposed policy. Force a cold initial prompt on both sides and verify zero cached tokens in the server timings. An unrelated request can leave a restorable prompt. Alternate AB, BA, AB. Record processed and cached tokens separately. Check cancellation, interleaved clients and opt-outs before claiming isolation.

On a 5,043-token Muse prompt with drafting off, both policies reused 5,044 tokens and processed 61 on the next turn. Median wall time for 32 generated tokens was 1.275 s native and 1.254 s with a session gate. Keep native. The earlier approximately 84% saving compared against forced misses. These short streams ended during reasoning. Measure the first nonblank answer from parsed SSE events separately from role, reasoning, progress and tool calls.

Compare both acceptance and time per committed token. A draft confidence cutoff of 0.35 reduced one width-11 prose run from 424 proposals to 223 for 96 output tokens. Verify exact outputs and repeat before promotion. Reject speed claims on different continuations.

## Diagnose HIP regressions

Compare stock, clean rebuild and patched rebuild separately. Hold the model, projector, KV type, context, batch and drafter constant. Run two uncached prompts per process. Check VRAM residency and repeat with smaller microbatches or a CPU projector. A severe IQ4_XS slowdown reproduced on a clean build at 512 but disappeared in separate 256 or CPU-projector screens. Investigate memory pressure and dispatch before assigning blame to compiler or kernel changes.

## Strix Halo NPU experiment

[NeuralSplice v1.0.0](https://github.com/joshuaswarren/neuralsplice/releases/tag/v1.0.0) inspired the asynchronous controller design. Its proxy was not used for these timings. This experiment used an independent CPU fallback and an advisory ONNX probe.

Windows enumerated the AMD NPU and registered the Vitis AI provider. One classifier profile showed 128 CPU events and zero Vitis AI events. Other compile attempts failed during virtual filesystem setup. No NPU acceleration was verified. Check node placement, cold compile, warm latency and IPC cost before claiming offload. Report CPU fallback explicitly.

Keep at most one pending snapshot of aggregate counts. Discard stale request, epoch or step replies. Never block GPU verification. Compare against a CPU rule and a lexical retrieval baseline. On a synthetic 100-file fixture lexical retrieval already found the expected file first for all 20 queries. The CPU reranker added latency. Test harder queries before adding an accelerator.

Never publish prompts, traces, local paths, private device identifiers or raw compiler logs.
