# Cross-device GPU tuning gate

1. Select both cards by device name and hardware identity. Record lead, helper, runtime version, link type, model residency, context allocation, and actual input size. Preserve the existing graph and event configuration as the control.
2. Time the lead stream wait separately from host head readback and expert statistics. Keep producer, consumer, and join intervals distinct. A timestamp on the lead stream alone cannot account for all helper work or host-side stalls.
3. Keep the system-scope release/acquire protocol and per-request sequence monotonicity intact when trying polling or launch changes. Use the same binary for switch-off and switch-on tests. Confirm that the switch and both devices were active. Reject partial output, any token mismatch, and suspiciously short results.
4. Compare per-workload token throughput across alternating runs after warmup. Keep a faster isolated kernel separate from end-to-end throughput. Measure whether any decrease in polling cost also reduces wall time.
5. Run local worker review between measurements when the engine uses both devices. For a single-device kernel, use the other device for candidate preparation and stop the worker before collecting authoritative timings.
6. Preserve the runnable baseline, tested source diff, reproduction commands, and output comparison in Git. Keep raw logs, extracted model weights, user paths, and chat history out of release commits. Record rejected variants in the ledger.
