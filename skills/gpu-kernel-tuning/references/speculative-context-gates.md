# Kernel tuning 2.1 · Speculative decode and context gates

1. Keep the executable, weights, precision, placement and generation length fixed when sweeping draft depth. Alternate configurations after warmup. Compare generated IDs at temperature zero.
2. Measure code, edit and a longer prompt separately. Report proposals, accepted drafts, decode throughput and prompt-processing throughput. A gain in one prompt class does not establish a model-wide gain.
3. Record allocated context, the actual input length and prefix reuse separately. Check expert residency and free VRAM on every device. A run with a large allocation verifies startup and the measured input length.
4. Distinguish standalone kernel timing, server decode timing and whole-request throughput. Verify the candidate dispatch before attributing a model-level change to a kernel.
5. Promote a change after repeatable end-to-end gains and the model's correctness gate. Preserve a documented opt-in profile when the benefit is workload-specific.

Inkling Mini GSQ on an RX 7900 XT improved from 116.57 to 182.10 tok/s on one code input with DFlash2 width six. The edit input improved from 110.86 to 127.77 tok/s. Ling Air Maya-M with a 131,072-token allocation improved from 47.44 to 60.97 tok/s on a 16K input using adaptive MTP. Greedy IDs matched within each A/B. These examples characterize measured workloads and configurations.

## Distinguish dispatch wins from draft-profile wins

A standalone matrix bandwidth gain can disappear in the full model. On RDNA 3, packing four IQ4_XS wave rows per group raised an FFN matrix from 705 to 717 GB/s, while the full-model switch-off/on result was 39.77/39.66 tok/s. Collect a verbose backend log to prove dispatch. The default llama-bench logger can suppress the marker from the experiment even when the kernel is active.

When a fine-tune performs poorly using a sibling checkpoint's draft profile, repeat an isolated all-layers-resident plain baseline. Sweep narrow widths such as 1, 2, and 4 before trying the original model's wider setting. Record any greedy token differences separately and restrict the faster setting to the measured backend and placement.
