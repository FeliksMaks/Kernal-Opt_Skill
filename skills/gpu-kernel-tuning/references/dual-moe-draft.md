# Dual-GPU MoE decode and speculative verification

Use this procedure when a second GPU handles a subset of experts while the primary runs the model and a draft head. The [worked GGUF example and noncommercial upstream patch](https://github.com/FeliksMaks/RDNA-Engine-Lab/tree/main/engines/nemochonk-95b/pyroclast-dual) are separate from this skill.

## Identify the work that actually runs

1. Inspect model metadata and quantization for both expert matrices. A checkpoint marketed as Q4 XL can use MXFP4 routed experts. Check the packed kind at dispatch, kernel names, device IDs and completed batch counters. FITQ2 Safetensors require their own reader and codebooks.
2. Keep the primary device, host threads, draft, vision, KV precision, context limit and prompts fixed. Compare a single-device control to the same executable with secondary offload. Recheck the real application command line. A planner can report a different depth or KV precision from the executable default.
3. Sweep the secondary layer range without changing the amount of reserved memory. In the worked example, nine of 28 MoE layers occupied 14.34 GiB on the second card. Starting at 0, 4, 9, 14 and 19 favored the original range for mixed use. A 0.35% coding gain at offset 4 cost 3.47% on prose.
4. Isolate input copies, kernel execution, readback and host waits. Keep routing order when accumulating weights. Compare GPU expert rows to the CPU, then use those same GPU rows as inputs to a CPU FMA reference for the reduction. Check idle tokens, mixed counts, ordering, finite values and full batches. On a 768-wide expert with ten routes and eight verification rows, reduction cuts maximum FP32 readback from 245,760 to 24,576 bytes. The extra launch and synchronization can consume that saving. In 512 batches the ordered reduction matched bitwise, yet its first speed screen regressed on matching replies.
5. Check every effective draft limit, including the server option, per-model cap, single and multi-chat paths, recurrent ring, hidden-state buffers, per-position confidence table, output mailbox and context boundary. Reserve the real input row. Keep lookup-only prediction separate. Test 0, the old default, the new depth and a clamped request. Verify the main model still evaluates proposed tokens and that rollback positions are valid.

## Measure and decide

Run at least three fresh paired rounds in alternating order after warmups. Save the prompt hashes and exact launch options outside public artifacts. Separate short code, prose, editing, long contexts and high reasoning effort. One fast edit can dominate a small code set. Compare accepted tokens per pass with latency per pass. Discount large improvements seen only when the generated text changes.

For saved non-streaming OpenAI-style results with server timings, run this from the results directory. Each prefix points to files such as qa1-2.json. Use the same task indices in each round.

```bash
python /path/to/paired_decode.py --pair qa1 qb1 --pair qa2 qb2 --pair qa3 qb3 --first 2 --last 12 --csv rates.csv
```

[The helper](../scripts/paired_decode.py) groups by round and prints both overall and matched medians. It checks prompt lengths but cannot identify two different prompts of equal length. Verify prompt hashes separately. It compares response messages, finish reasons and completion lengths. Use generated IDs or teacher-forced logits for numerical parity. An empty matched round makes the matched median undefined. Keep private responses out of commits.

On the example RDNA 3 pair, three to five guesses gave 228.43 → 231.17 code tokens/s with 21/21 matching code replies. Seven of nine prose replies matched. The matched subset of all requests gained 0.99% over 31/33 pairs. The edit fell 0.30%. A single six-guess screen lost on prose and LRU. Re-measure for the intended workload and keep a rollback option. Test a real image, an OCR fixture, a follow-up text request and remote streaming after deployment.

## Measure the first secondary batch after a gap

Record the time from the first route mailbox arriving to the service thread posting the reply. Count expert rows at the same time. Group by layer and sum over complete passes. This interval includes host work, transfers and synchronization. It can overlap primary work, so use end-to-end decode to decide. The time between consecutive mailbox arrivals belongs partly to the preceding layer. The interval across a pass boundary also includes drafting, sampling and possibly another request.

In one 1,536-pass screen, consecutive layers 0 through 8 each averaged 33.4 secondary rows per pass. The first took 552 microseconds of service, the last 161. Replacing layer 7 with 27 based on estimated cache misses created an isolated batch that took 492 microseconds. Secondary service rose from 2.049 to 2.496 ms per pass. CPU service barely changed (1.896 to 1.889 ms). Matching replies lost 2.21% (9 of 11 matched). Prefer contiguous placement as the first control. Isolate clock ramp, queue wake-up and bus contention before attributing the difference to hardware.

Reducing the swap limit from 32 to 12 in a separate screen increased CPU expert rows from 57.6 to 74.0 per pass. Matching replies lost 0.51%. Check actual misses before reducing transfers. Exclude runs that overlap a build, even one at low scheduling priority.

For a bounded warm-up, issue one scratch-only job on the secondary stream when a real pass is queued, before waiting for its routes. Skip the first pass. Require valid device inputs, dimensions and kind from the preceding dispatch. Keep every overwrite and consumer on that stream. Avoid a polling loop or persistent workload. Compare with the feature disabled in the same binary and with the deployed binary. A one-row launch gained 1.29% on 25 matching replies across three pairs here. A 32-row launch gave little more in one screen. Check power separately.

If a SIMD reference test crashes, inspect the faulting instruction and address alignment. A synthetic byte vector may lack the 64-byte alignment of a real expert allocation. Reproduce the production alignment in the fixture, keep the allocation alive, and leave the numerical checks intact. For server tests, wait for a successful health response on the intended ports. Model metadata can be available while the weights are still loading.

## Separate card count from speculation

Compare the same binary, model, projector, prompt order and CPU affinity on both placements. Start a fresh process for each setting. Record readiness separately, wait for health, warm up, then time full requests. Include a short answer after a long prompt, ordinary generation, repetitive editing and a reasoning request. Keep the two warmups out of averages. For each request retain prompt and generated lengths, cache hits, prompt and decode milliseconds, elapsed time, proposed and accepted counts, and a private reply comparison.

For this NemoChonk implementation, the useful controls are:

* Keep the Q8 head loaded and use --guess 0 to disable both MTP and text lookup at constant model allocation. Verify zero proposals.
* Use --draft off with positive --guess to leave text lookup available without the head. This also frees memory. Check measured expert slots before attributing the whole difference to algorithm choice.
* Use the Q8 head with --guess 3 and --guess 5. Leave --copy 7 fixed. Repeat the preferred depth in reverse GPU order. Counters combine MTP and text lookup. A depth cap describes the head, not the number accepted per pass. The confidence filter can stop early, and the engine temporarily pauses costly drafting.

Report both the arithmetic mean of per-request decode rates and the total wall time. Fast repeated text can dominate that mean. For an aggregate decode rate divide the sum of generated tokens after each first token by the sum of decode seconds. Check matching replies separately and distinguish thinking tokens from visible output. An apparent single-card lead can arise during loading or prefill even if the second GPU wins during generation.
