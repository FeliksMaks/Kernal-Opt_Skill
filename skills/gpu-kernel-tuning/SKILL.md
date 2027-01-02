---
name: gpu-kernel-tuning
description: Speed up the GPU kernels of any local LLM engine that already works, for any model (MoE, dense, looped, hybrid), quant and GPU (proven with HIP/ROCm on AMD RDNA 3; the method carries to CUDA, SYCL and Metal) - decode tok/s, prompt (prefill) tok/s and first-prompt time - without changing its output. Finds kernels that wait on memory latency, batches their loads bit-for-bit, moves prompt work onto the matrix cores, removes launches, copies and first-launch costs, and proves each step with alternating A/B runs and a token check. Use when asked to optimise, rewrite or port GPU kernels, raise decode or prefill speed towards the bandwidth ceiling, or work out why an engine is far below it.
---

# Tuning the GPU kernels of a working LLM engine

For split MoE inference and draft depth experiments, use [dual-GPU decode and verification](references/dual-moe-draft.md) and [the paired reply analyzer](scripts/paired_decode.py). Check per-model caps and actual device dispatch before interpreting speed changes.

Taken from a port of an MoE model (Inkling-2-Mini, IQ4_XS GGUF) to an RX 7900 XT and a Radeon 8060S. Its numbers are in
`references/case-study.md`. They show what kind of step pays, not what your model will get.
For every other model, quant, GPU or engine start at `references/any-model.md`: a worksheet and tables of where to look first.

No engine source, only serving flags? This skill does not apply. No correctness reference yet? Make one first
(`references/correctness-gate.md`).

## Done means

- [ ] A ledger (`PROGRESS.md`) with the ceiling, the baseline, and a line per attempt: change, numbers, kept or dropped.
- [ ] Every kept step: the median of >= 3 alternating rounds is better, and the generated ids are the same as before
      (or, if they differ, the token gate did not get worse - step 5).
- [ ] The final build passes the gate on every GPU it ships for.
- [ ] The report says what did not work and what was not tested.

## Harness notes

- A build or benchmark of more than ~2 minutes goes in the background with its output in a file. A tool call that timed out
  may still be running: look before you start it again. Two runs on one GPU ruin both numbers.
- Write scripts to a file with your file tool, then run the file. Inline commands lose backslashes and quotes.
- Read only the part of a source or log that you need. Engine sources are often over 5,000 lines.
- Stop only processes you started, by PID. Do not kill by image name, delete files, commit or install without being asked.
- Keep the sources and the binary of every kept step, so that you can go back.

## Steps

0. **Worksheet.** Fill in `references/any-model.md` for this model, file and machine, from the header and measurements.
   You should see: a weight type for every tensor group and layer, and no empty ceiling row. A new file of a model the
   engine already runs: list the formats it adds and check that every kernel switch knows them.

1. **Baseline.** Pick the GPU by name (HIP's device order can change between boots) and check that nothing else uses it.
   Run prompts of ~30, ~500, ~4,000 and ~32,000 tokens (as far as the context allows), >= 200 generated tokens, greedy, with
   the settings the user runs. `scripts/ab.py` does one length. Write down the medians and the ids.
   You should see: decode spread within ~2%. If not, something else runs, or the GPU is hot or power-limited. Fix that first.

2. **Ceiling.** Decode: bytes read per token (dense weights + the experts in use + KV) / measured read bandwidth. 60-70% of
   it is good, 80-85% excellent. Prompt: the operations of the largest kernel group / the GPU's matrix rate,
   **measured** (`scripts/matrix_peak.hip`). A rate worked out on paper was 30% too low here and hid the headroom.
   Use both to say early if a target cannot be reached.

3. **Find where the time goes.** In this order; stop at the first that answers the question:
   - *Duplicate, do not skip.* Launch one kernel group twice (it writes the same output again) and compare the token time.
     The difference / launches is the cost. It is a floor, because the second run reads from cache.
     **Never skip a group to time it**: stale indices downstream can read outside buffers and hang the GPU.
   - *Cost against bytes.* Per group: time per launch against bytes / measured bandwidth + launch cost. Over about three
     times that, it waits for single loads (here: 13 us for 59 KB). Those are the cheapest wins (4a).
   - *Queueing against waiting.* Time the host part of a token. If it is a large part, fewer launches are the lever (4f).
   - *First prompt against second.* Run the same prompt twice in one process. A big gap is start-up cost (4e).
   - *Runtime settings before kernels.* Prompt chunk size, batch and buffer sizes: a chunk of 4,096 tokens instead of 2,048 gave
     5-8% and no code. Check that it still fits in VRAM at the longest context.
   - *Per GPU, then per kernel, minus the sync floor.* With several GPUs, time each GPU's segment first. Per kernel,
     measure the floor (the smallest kernel with a sync) per GPU and subtract it: on an eGPU it was 0.1 ms, which makes
     every small kernel look slow. If the kernels' sum is well under the graph's time, the cost is between them.
   - *Why a matrix kernel is under its peak*: `scripts/tile_layers.hip` adds barriers, decode and loads one at a time.
   - A profiler that synchronises after each kernel overstates small ones. Confirm with the A/B.

4. **Change one thing, behind an environment variable that turns it off.** Read the matching section of
   `references/patterns.md` before you write code.
   a. Batch the loads of small kernels (router, gates, norms, combine): same sums, same order, same bits.
   b. Prompt: one launch per layer on the matrix cores, not one per expert.
   c. Put the odd weight formats into the same tiles.
   d. Read inputs where they lie and write outputs to their place: no gather, unpack or copy passes.
   e. Warm up at load: full-size buffers and each kernel's first launch, then reset the state it wrote.
   f. Fuse launches that always follow each other.
   g. Prompt attention: one lane per query, the bias computed in the kernel.
   h. Narrow formats (FP8, 4-bit) into the matrix cores by moving bits, not converting values; scales absorb the factor.
   i. Check every path a setting switches: an option such as an FP8 cache can still run an old kernel.
   j. A new quant of the same model: give each of its weight formats a compiled kernel; the old list leaves them on the
      general path.
   k. Dense weights in a mix of formats: requantize to the fast path's format at load, gated, with a switch.
   l. Graph time far above the sum of its kernels: look for event joins between streams; run small side work inline.

5. **Check the output before you believe the speed.**
   - Same ids as the old build at every length: go on.
   - Ids differ: run the token gate (teacher-forced top-1 against llama.cpp; `references/correctness-gate.md`). Accept if
     agreement is not lower than the old build's and each new miss is a near tie (reference top-2 gap < 0.5).
   - Near the pass line, or fewer than 500 positions: make a longer reference (>= 3,000 positions, prompts of 1-3K tokens)
     and compare the KL of both builds to an independent path, such as the unfused kernel. Report the number of positions.
   - A kernel that differs is not necessarily the wrong one. The old one can be further from the reference.

6. **A/B**: `python scripts/ab.py ...`, >= 3 rounds, one binary with the switch on and off when possible. Keep a gain only if
   the median improves by more than the baseline's spread. Run every prompt length and every GPU: a gain on one GPU is often
   nothing on the other.

7. **Write it down**, kept and dropped, save sources and binary, go to step 3. No pattern fits: `references/any-model.md`,
   order of work, point 4.
   Three honest attempts in an area without a kept gain: the area is exhausted. Say so and take the next one.

## Decisions (and why)

- Exact changes first: they need no quality argument, and gave most of the decode gain.
- A switch per change: one binary, no build noise, and a regression is found in minutes.
- Only exact or gated changes become defaults; the rest is opt-in and the user decides.
- Measure with the launcher's environment variables: without them the numbers are not the user's.

## Don't

- Don't skip launches to profile. It wedged a card, and only a restart brought it back.
- Don't reorder a reduction (float4 loads, other lane counts, other tile widths) and call it exact. Compare the ids.
- Don't duplicate a matrix-core loop for a fast path without `scripts/kregs.py`: one copy more spilled registers, 5 times slower.
- Don't unroll everything. Loads in flight help kernels that wait; in kernels that stream they only cost registers.
- Don't trust one short-prompt number: at 128-511 tokens the spread can be 20%, and the first launch hides in it.
- Don't keep the logit dumps of a gate run. Long ones filled a disk with 42 GB. Delete each after scoring.
- Don't compare with another engine's published number. Run it on this machine with the same file and lengths.
- Don't report a speed before the gate. A new file whose loop keys the engine did not find ran each layer once and was
  "faster"; only the gate (70%) showed it.
- Don't trust an A/B whose configs give identical ids and speed when the change is not exact: check that each run loaded
  the model and settings you meant.
- Don't promise a speed-up from a smaller quant before you compare bytes per token with the token time
  (`references/case-study-2.md`). Where decode is bound by per-step cost, the smaller file only helps when it fits where the
  larger one does not.
- Don't move layers to the faster card without measuring a layer's cost there: over USB4 a layer cost the same on the
  eGPU as on the iGPU (latency, not bandwidth), and one layer too many pushed it out of VRAM.
- Don't trust a CUDA codebase's capability checks on HIP (`major >= 8` is true on RDNA 3 and changes data-type paths),
  and test any vision path with a trivial image first.
- Don't let an override fail quietly: a layer-split variable whose total was off by one was ignored without a word.
- Don't assume matrix-core tiles win for every product: with many experts and few rows each, a tile can be slower than
  the token-style kernel. Measure each matrix separately.
- Don't let an A/B harness leak settings between runs: a PowerShell script that set variables in the caller's scope
  ran the "default" config with the previous config's switch still set, and showed no difference.
- Don't size a multi-GPU split for the context you tested: the KV cache grows with it and the split that fit at 8K
  spilled at 64K.

## Measure the kernel and the model separately

- Establish a read-bandwidth reference on each GPU with data larger than its last-level cache. Use GPU event timestamps, a read checksum, a geometry sweep and repeated trials. Keep advertised bandwidth, measured streaming rate and effective packed-weight bytes per second separate. Physical memory-controller utilization requires hardware counters.
- Estimate weight traffic from the actual checkpoint. Count selected experts, distinguish an embedding lookup from the full output head, and account separately for MTP, KV, host transfers and reused weights. Prioritize operations by time and data volume. A large gain on a small share of the work can disappear in a full-model benchmark.
- Check candidate output before timing. Use the same binary and a narrow dispatch toggle when comparing full-model runs. Keep prompts, generation limits, context and sampling fixed. Remove first-load warmup from steady-state rates and report it separately. Compare greedy token IDs or API output hashes.
- Validate a launch fusion using the loader's actual pointers, output layout, route permutations and per-projection scales. Keep independent transforms when scales differ. Compare with separate device launches and an independent reference, reporting byte parity and numerical tolerances separately.

## Verify before you say you are done

1. `python scripts/ab.py --help` runs; the last A/B of the final binary against the baseline is in the ledger.
2. The gate of the final binary, per GPU, is in the ledger as matches / positions.
3. The final binary comes from the saved sources: build once more and compare ids.

Then reply with a table (length x GPU: before, after), matches / positions, what was dropped, and what was not tested.

## Files

- `references/any-model.md` - the worksheet, and where to look by architecture, weight type, GPU and engine.
- `references/correctness-gate.md` - the teacher-forced token check against llama.cpp.
- `references/patterns.md` - code for step 4, and how to recognise each case.
- `references/case-study.md` - the Inkling port: numbers, dead ends, mistakes; how this skill was tested.
- `references/case-study-2.md` - a second quant of the same model, a second model (hybrid MoE on two GPUs), and the
  mistakes made on the way.
- `references/llama-cpp-vulkan-rdna3.md` - a worked llama.cpp Vulkan case on RDNA 3 (dense Q4_K): ceiling math, the
  narrow-N verify GEMM tile cliff and the upstream cm1 MMQ shader PR (+25% prefill), the runtime codegen trap, the
  MSVC build recipe, the greedy gate, and the speculative draft-length re-sweep.
- `references/llama-cpp-hip-windows-rdna3.md` - building llama.cpp HIP on Windows with the ROCm wheel SDK (VS 2022 toolset), DFlash2 verify-cap and LDS-halving patch A/B (they did not transfer), code vs prose prompt mix, visible vs effective tokens/s.
- `scripts/kregs.py` - registers, spills and shared memory per kernel of a built exe (AMD).
- `scripts/matrix_peak.hip`, `scripts/tile_layers.hip` - the matrix cores' real rate, and what a tile loses to each part (RDNA 3).
- `scripts/make_reference.py`, `scripts/score.py` - a llama.cpp reference and the token gate.
- `scripts/ab.py` - alternating A/B of engine commands: medians, spread, ids.


---

## General AMD RDNA 3 / 3.5 Playbook (Vulkan & ROCm HIP — Small-Model Ready)

Use this playbook when tuning any local LLM engine on AMD RDNA 3 (`gfx1100` / `gfx1101`) or RDNA 3.5 unified-memory (`gfx1151`) GPUs under Windows or Linux — including when an autonomous tuning loop is driven by a **smaller local coding model** running on one GPU while benchmarking the target engine on the other GPU.

### Small-Model Autonomous Loop Guardrails
1. **Compute the physical ceiling first:**
   - Plain decode ceiling (tok/s) = `Effective DRAM Bandwidth (GB/s) ÷ Active Weights Read per Token (GB)` (include looped layers!).
   - Speculative verify-window ceiling = `Expected Accepted Tokens ÷ (Verify Window Bytes ÷ Effective BW + Draft Step Time)`.
   - Never guess where time goes — run a per-stage profiler (`kprof` / GPU timestamps / stage duplication) first and attack ONLY the #1 stage.
2. **One change per commit, mandatory A/B, strict parity gate:**
   - Change **one kernel or tile parameter at a time**.
   - Run alternating A/B (old vs. new) on the **same prompt and greedy seed**.
   - Verify exact output parity (same greedy token IDs or teacher-forced top-1 match). **Revert immediately** if throughput drops or output diverges.
3. **Device & memory safety:**
   - Always select GPUs by **device name** (Windows HIP/Vulkan indices swap across reboots) and compile for all present targets (`gfx1100;gfx1101;gfx1151`).
   - Never run two heavy GPU benchmarks on the *same* GPU simultaneously. If using a local tuner model on the iGPU while benchmarking on the eGPU (or vice versa), pin each process strictly to its own GPU on separate ports.
   - Respect Host RAM vs. UMA split: keep host-side caches bounded (e.g. `<= 256 MiB` on 16 GB host RAM; `<= 8–12 GiB` pinned overflow on 32 GB+ host RAM).

### Proven RDNA 3 / 3.5 Kernel Patterns
1. **100% SIMD Lane Utilization on Sub-Block Reductions (Wave32):**
   - Check `n_subblocks = K / block_size` against `wave_size = 32`. If `n_subblocks % 32 != 0` (e.g. `72` or `36` sub-blocks), 32 lanes/row wastes 25–44% of wave cycles on the tail iteration!
   - Fix: assign **8 lanes/row (4 rows/wave)** when `n_subblocks % 8 == 0` (`72 / 8 = 9` exact iterations, 3 XOR shuffles) and **4 lanes/row (8 rows/wave)** when `n_subblocks % 4 == 0` (`36 / 4 = 9` exact iterations, 2 XOR shuffles).
2. **VGPR Occupancy > Wide Unrolling on RDNA 3 (`__launch_bounds__` + `NC=4`):**
   - RDNA 3 wave occupancy drops sharply past ~64–96 VGPRs/lane.
   - Always annotate hot kernels with `__launch_bounds__(block_threads)`.
   - On grouped multi-token MoE verify kernels, chunk token accumulators to `NC = 4` (not `8`) and keep register tiles compact (`4×4` = 16 float accumulators/lane).
   - *Verified RDNA 3 A/B trap:* `8×8` register tiles (64 accs/lane), `uvec4` 128-bit loads that double live register count, and `64×64` LDS tiles with two barriers per 16-element k-step all regressed against a **barrier-free `4×4` `uvec2` FMA tile**.
3. **Windows AMDVLK `GL_KHR_cooperative_matrix` Fallback:**
   - If a Vulkan driver crashes on BDA `coopMatLoad` prefill shaders on Windows, keep native WMMA for Linux Mesa RADV and dispatch a **barrier-free `4×4` `uvec2` FP32 FMA shader** under `NO_WMMA=1` on Windows — unlocks 4×–20× prefill over scalar matvec fallback.
4. **Type-Specialize Multi-Row Quant Kernels & Use Dword/Vector Loads:**
   - Never leave a runtime `switch (quant_type)` inside a multi-row `__global__` kernel (`mv_blocks_multi`): template on `<TYPE, MT>` so the compiler dead-code-eliminates unused quant paths and halves VGPR count.
   - Replace byte-by-byte `Q6_K` weight loads and scalar `uint16_t` activation loads with 32-bit dword loads (`ql`, `qh`) and 64-bit `uint2` (`__half2`) / 128-bit `float4` activation loads.
5. **Eliminate Un-Graphed Launch Overhead in Speculative Drafters (Fusion + HIP Graph Capture):**
   - On Windows WDDM, every un-graphed launch costs ~20–30 µs. Fuse adjacent drafter ops (`Q+K+V` in 1 GEMV, `Gate+Up+SiLU` in 1 GEMV, `Conv+ResidualAdd` in 1 kernel, single-kernel block init instead of `cudaMemcpyAsync` loops) and unlock full block width with an online confidence-vs-latency width policy.
   - **Pre-record the entire drafter forward pass into a HIP Graph (`hipStreamBeginCapture` / `hipGraphLaunch`):** keep only pointer-varying init (`df_init_h_kernel`) and a tiny 8-byte H2D parameter upload (`d_params[2] = {pos, anchor}`) outside the graph, and capture two graphs (single-block attention for `nk <= 256` with fixed shared memory, and fixed-`S=16` split attention for `nk > 256` computing `per = (nk + S - 1) / S` inside the kernel). Eliminates ~45 un-graphed launches per verify step on Windows WDDM.
   - **Apply 8-lane / 4-lane sub-warp reductions to plain-token `row_dot_i8` expert kernels too** (`72 / 8 = 9` exact iters for gate+up, `36 / 4 = 9` exact iters for down, `__launch_bounds__`): delivered **+9.7%** plain decode on 84-CU discrete RDNA 3 and **+8.7%** on 40-CU RDNA 3.5 UMA with identical token prefix.
   - **Zero-LDS pre-quantized plain-token experts (`IK2_TOK_PREQ=1`):** Never re-quantize the same activation vector into LDS inside all `72 × S` expert blocks; run one tiny `i8_quant_tok_rows_kernel<<<S, 64>>>` into L1-cached global memory so the expert kernels run with **0 bytes LDS** and **0 `__syncthreads()`** — delivered another **+5.6%** plain decode (`112.3 -> 118.6 tok/s`, bit-exact) on RX 7900 XT.
   - **Fuse adjacent full-width (`C = 2304`) verify-window kernels (`moe_combine_f32 + conv_block`):** Eliminated 48 launches + 3.54 MB of `W.tmp` round-trips per verify window (**164.2 -> 176.1 tok/s** peak, bit-exact). *Dead-end rule:* do **not** fuse tiny 8-block kernels inside an already-captured HIP Graph (`df_conv_add_rms`: −1.5%) or serialize an 8-block parallel kernel onto 1 block (`route_and_group`: −0.5%).
8. **Small-Model Autonomous Compile → Parity → Hill-Climb Recipe (HIP & TensorFold-Ready):**
   - **Disable long `<think>` chains** (`enable_thinking=false` / `reasoning_effort="off"`) when delegating direct kernel code to a 30B–35B local coding model so it doesn't exhaust `max_tokens` inside reasoning.
   - **Keep prompts compact (<250-line standalone kernels)** and wrap compilation + GPU execution in a tiny batch/shell runner that feeds the first 35 lines of compiler errors or exact `max_abs_err` back to the model (3–5 self-fix rounds).
   - **EXL3 / QTIP on RDNA 3 Wave32:** Implement 16-point Walsh-Hadamard (`fwht16`) using 4 `__shfl_xor_sync(0xffffffffu, ...)` butterfly stages (`o = 1, 2, 4, 8`: `v = (lane & o) ? (other - v) : (v + other)`) with `0.25f` scale (zero LDS, zero barriers). **Deadlock rule:** NEVER call `__shfl_xor_sync(all_lanes_mask, ...)` inside a divergent branch like `if (lane < 16)` — run shuffles unconditionally for all 32 lanes and guard only the final store! Expose `extern "C"` C-ABI launchers (callable from Zig / TensorFold on both Windows and Linux), coalesce trellis tile loads (`uint2`/`uint4`), and parallelize K-tiles across lanes (`split-K` when `N` is small like `512 × 2048`).
6. **Zero-Spill Multi-GPU Splits & Host Prefetch:**
   - Never let an eGPU + iGPU split spill even 10% of experts to NVMe SSD when a slightly more balanced split fits 100% resident across both GPUs.
   - When large embedding/PLE tables stream from NVMe, batch OS prefetch (`PrefetchVirtualMemory` on Windows / `madvise` on Linux) and add a small direct-mapped in-RAM row cache (bit-exact) to eliminate repeated page faults.
7. **Bandwidth-Dependent & CU-Count-Dependent Tuning (Always A/B per GPU!):**
   - Requantizing dense `Q8_0 → Q6_K` helps on lower-bandwidth unified memory (~240 GB/s) where DRAM bytes dominate, but can regress on high-bandwidth discrete GPUs (~775+ GB/s) where extra `Q6_K` unpacking ALU costs more than saved bytes.
   - **Workgroup count vs. CU count (`MV_WAVE4` & `MVR_IQ_RPG`):** High-CU discrete GPUs (84 CUs, RX 7900 XT) need smaller `RPG` (`8/32`) + `Wave32` to spawn enough workgroups to saturate all CUs (**+6.1%**), whereas lower-CU unified-memory iGPUs (40 CUs, Strix Halo 8060S) already saturate all CUs with `Wave64` + `RPG 16/64` (**92.8 tok/s = 94.1% of bandwidth ceiling**, vs. −18.6% with `Wave32 + 8/32`). Always store per-GPU launch overrides rather than one global setting!


## RDNA 3 (gfx1100 / gfx1151) Dense BF16 Decode & WMMA Prefill Patterns
- **Zero-LDS All-32-Lanes-Active Wave32 Decode:** When a 1-wave-per-column BF16 GEMV stages weights in LDS and lets only 8/32 lanes compute to preserve group-128 order, replacing LDS staging with all-32-lanes-active `4× u32x4` (128-bit) non-temporal global loads + a single 5-step Wave32 `__shfl_xor` reduction at K-end eliminates `s_waitcnt lgkmcnt(0)` stalls and bank padding, reaching **97.5%–99.2% of theoretical HBM/GDDR6 bandwidth** on cold 512 MiB rotations.
- **Avoid Duplicate `__shared__` Allocations in Conditional WMMA Dispatch:** Never inline both a ~40 KB WMMA tile (`wmma_gemm_tile`) and a ~42 KB scalar `dot2` tile (`gemm_tile`) inside the same `__global__` function via a runtime `if (m >= 16)` branch — LLVM sums both static `__shared__` regions (`82 KB > 64 KB` RDNA 3 LDS limit) and fails compilation. Use `#if TF_DEVICE_WMMA_GFX11 ... #elif ...` (routing `m <= 4` to a separate Wave32 decode kernel) to unlock **2.8×–3.37× faster BF16 prefill** (`~66 TFLOPS` on 84-CU RDNA 3).


## TensorFold (Zig + ROCm/HIP) Windows & RDNA 3 Tuning Playbook
- **Windows ROCm 7.x Dynamic Loader Priority:** On Windows, search `amdhip64_7.dll` and `amdhip64_6.dll` **before** unversioned `amdhip64.dll` (otherwise Windows loads `C:\Windows\System32\amdhip64.dll` from an older display driver, which lacks newer symbols like `hipGetDevicePropertiesR0600` and breaks VMM/memset behavior). Always allow a `TENSORFOLD_HIP` / explicit DLL override and fall back from `hipGetDevicePropertiesR0600` to `hipGetDeviceProperties`.
- **Compiling `.hsaco` Code Objects on Windows with Spaces in Paths:** ROCm's `hipcc.exe` splits paths containing spaces when forwarding arguments to `clang.exe`. Wrap the device compiler with a thin shim that initializes VS 2022 `vcvars64.bat` (avoiding newer VS 18 `<cmath>` conflicts with ROCm LLVM), injects `-D_USE_MATH_DEFINES` (needed for MSVC `<cmath>` constants such as `M_SQRT1_2`), translates `--genco` → `--cuda-device-only -O3 -x hip`, and invokes ROCm's `clang++.exe` directly.
- **EXL3 `2.5 bpw` (`K2 = 5`, 40 words) on RDNA 3:** Real EXL3 QTIP (`mul1 = 0x83DCD12D`) decodes two 16-bit windows per instruction chain using hardware `__builtin_amdgcn_alignbit`, `__builtin_amdgcn_ubfe`, `__builtin_amdgcn_sad_u8`, `__builtin_amdgcn_sad_hi_u8`, FP16 FMA (`0x1EEE` / `0xC931`), and `__builtin_amdgcn_fdot2`. For half-bit widths (`K2 = 5`, `40` uint16 words = `20` uint32 words), `stream_end<5>(p0 + 1) - stream_end<5>(p0) == 3` for every even `p0`, and `8 * 20 / 32 = 5` exact `uint32` words per lane — instantiate `K2 = 5` in both plain and routed EXL3 launchers and allow `last == 40` (`halves = 5`) in the checkpoint width parser.
- **Per-Architecture Routed Prefill Tuning (`.zon` / Registry Crossovers):** Always run the engine's quantized prefill sweep (`zig build hip-affine-tune -Dhip=true -Dhip-arch=<arch>`) on the target GPU. On `gfx1100` (84 CUs), the K-parallel routed tile (`mlx.routed.prefill.kp3`) beats `matrix` by **13%–16%** up to 41 tokens (`336` routed items at 8 experts/token, up from `300`), while `matrix` beats scalar `gemm` by **1.84×–2.15×** from 42 to 2048 tokens.
- **Hybrid Local-Model + Verifier Workflow:** Offload 80–90% of bulk kernel/code drafting to fast local MoE models (90–100+ tok/s) using locked test/benchmark harnesses, explicit math specs, and capped reasoning effort (`low`/`medium` so thinking models don't exhaust `max_tokens` inside `<think>`), while keeping architecture-level diagnosis (LDS limits, ABI/DLL mismatches, bit-exact regression checks) in the orchestrator loop.

---

## Verified RDNA 3 / 3.5 (`gfx1100` / `gfx1151`) Additions
- **Explicit `address_space(1)` non-flat global loads (`__HIP_DEVICE_COMPILE__` guarded):** Replacing flat `__ldg` / generic pointer loads with `(const T __attribute__((address_space(1)))*)(uintptr_t)p` emits `global_load_b32`/`b128` instead of `flat_load`, yielding `+2.0%–3.5%` bit-exact decode gains across both discrete RDNA 3 and unified-memory RDNA 3.5.
- **Profile before optimizing small kernels:** Per-layer launch/dispatch overhead on Windows WDDM can dominate tiny elementwise/combine kernels (`router` + `combine` > `experts` in wall time); prefer HIP Graph replay or Linux `/dev/kfd` over micro-tuning bandwidth of small-vector kernels.
- **EXL3 (`mul1` trellis) tuning rules:**
  - Keep coalesced LDS staging (`st`) + 8-wave occupancy (`n/128 >= 16`) + hoisted LDS loads + dual-chain accumulators (`+10.5%` verified, `165.9 -> 183.4 GB/s` on 800 GB/s RDNA 3).
  - Do **not** remove LDS from EXL3's sliding bitstream (regresses `-21%` due to uncoalesced scalar loads).
  - Replacing the 4-byte sum with `v_sad_u8` alone is timing-neutral; breaking the VALU ceiling requires pre-rotated `FWHT128` + INT8 `v_dot4_i32_iu8` (`- 510 * sum(x_i)` group correction).
- **Transferable `ROCm/plasm` patterns:** Two-stage 2-bit Lloyd-Max screened LM head + exact top-K rescore (`2x–8x` less vocab traffic, exact greedy parity); deduplicated active-expert MoE dispatch across speculative verify batches (`B=4..8`).

## Bounded local-model assistance

Give the local worker one concrete tuning hypothesis, a small output budget and a bounded retry count. On a two-device system, place the worker on the opposite device for candidate preparation. Stop it before collecting final timings. When the measured engine uses both devices, give the worker a turn only between runs. Log the hypotheses and gates privately, and promote only verified, reproducible improvements.

Use [Speculative decode and context gates](references/speculative-context-gates.md) to compare draft widths and context allocations. Separate actual input length from reserved context, and record prefix reuse and token parity.

For multi-GPU inference, use [Cross-device GPU tuning gate](references/cross-device-gating.md) to review synchronization, worker placement, and Git promotion.

For mixed-quant Vulkan projections or a HIP drafter on a second card, use [RDNA 3 speculative projection checks](references/rdna3-speculative-projections.md). Replay adaptive widths before attributing a speedup, keep snapshot boundaries fixed during parity checks and benchmark against the best existing speculative mode.

See [Native cache, draft and NPU checks](references/native-cache-npu.md) for controlled prefix comparisons, HIP regression diagnosis and verified accelerator placement.

### Portable RDNA 3 `IQ1_S` MoE Kernel & CPU-Bound Amdahl Lesson
- **Zero-LDS L1 codebook beats `8 KiB` LDS reloads on `IQ1_S`:** On RDNA 3 (`gfx1100`/`gfx1101`), skipping the `8 KiB` `iq1s_grid` LDS copy + `__syncthreads()` and reading the codebook through L1 with explicit `address_space(1)` non-flat loads, hoisted `4×RPT` lookups before the first `__builtin_amdgcn_sudot4(true, a, true, b, c, false)` (`v_dot4_i32_iu8`), `RPT=2` activation reuse, `UNR=2` dual sub-block flight, and `BT=128` delivered **`2.06×` GU / `+15.1%` DN** (`gfx1100`) and **`1.49×` GU / `+20.6%` DN** (`gfx1101`) on cold multi-expert (`G=6`, `382 MiB`) benchmarks with `diff=0.00e+00`.
- **Amdahl reality check for 3-tier offloaded MoE:** When GPU resident experts take `~1.5 ms/tok` while the CPU+NVMe lane takes `45–60 ms/tok`, even a `2×` GPU expert kernel speedup moves end-to-end decode by `<1%`. Always prioritize RAM-store slot density, NVMe latency, and CPU SIMD kernels first.
- **Persistent grids & exact rounding:** Always test persistent grids (`DS4_IQ_PERSIST=1`) explicitly on high-CU discrete GPUs (`sms > 60`), and preserve exact `fma_no_contract` accumulation + matching lane reduction order (`LPR`) before enabling custom kernels on lossy top-k paths.
- **Check `Q5_K` dense sub-warp coverage too:** Engines that add `LPR=8`/`LPR=16` fast paths for `Q6_K` and `Q8_0` often miss `Q5_K`. Whenever `K / 32` is divisible by 8 and not 32 (e.g. `K=1280 → nsb=40`), switching `Q5_K` from `32` to `8` lanes/row (`4` rows/warp, zero LDS, `sudot4`/`dp4a`) eliminates the `37.5%` idle-lane tail (`+28%–45%` cold BW standalone). Do **not** switch large `K >= 4096` shapes (`wo_b`) to `LPR=8` — keep `LPR=32` there.
- **Always validate `DS4_SPLIT` / layer balance alongside `reserve-mib`:** Asymmetric VRAM cards often auto-split layers by memory ratio rather than decode latency; profiling per-GPU stage times catches `2–3 ms` imbalances that a 1–2 layer shift closes cleanly.

### Portable CPU AVX-512 VNNI Trellis MoE & Multi-GPU Build Lessons
- **Zero-stack AVX-512 VNNI + `VPSHRDV` for CPU-tier trellis MoE (`FITQ 2.0`):** When routed MoE layers overflow VRAM onto DDR5 and a GPU `GTT` trellis kernel stalls on PCIe latency, execute `T <= 16` decode on physical CPU cores using `_mm512_permutex2var_epi32` + `_mm512_shrdv_epi32` (1-cycle funnel shift, zero stack spills) + `_mm512_mullo_epi32` + `_mm512_dpbusd_epi32` (64 `u8 × i8` MACs/cycle).
- **Physical cores > SMT & unique-expert batching:** Always sweep `nt = physical_cores` vs `2 × physical_cores` (SMT) — bandwidth-bound AVX-512 VNNI MoE often gains **`+14%–17%`** on physical cores alone (less L1/L2/DDR5 contention). For speculative verify (`T >= 2`), deduplicate active experts across draft tokens so each unique matrix is read once from DDR5.
- **Avoid `-march=znver5` on HIP host/device mixed entrypoints if Clang rejects `__builtin_cpu_init()`:** Compile the offending `main.cpp` translation unit without `-march=znver5` while enabling `-march=znver5` specifically on the CPU SIMD kernel `.hip`/`.cpp` objects (`model.hip`, `loader.hip`).
- **Per-GPU VRAM reserve (`--reserve-gb A,B`):** Asymmetric dual-GPU layer-split engines may need extra scratch headroom on the *secondary* GPU (`B`) without shrinking the primary GPU's (`A`) resident expert pool; always expose per-device reserves.

### 3-Tier Hybrid MoE, Full-Layer Overlap, Parallel FWHT & Long-Context Vision
- **Overlap routed secondary-tier MoE with primary-GPU attention + shared MLP (`moe_shortcut_pos1`):** When an architecture computes its MoE shortcut/read norm *before* attention/SSM, launch the secondary-GPU and CPU-tier routed MoE work immediately on an auxiliary stream/thread pool, then run the primary GPU's attention/SSM + shared MLP in parallel before joining (`+22.8%` plain decode with 0 extra hardware).
- **Use cached `hipHostMallocNonCoherent` for CPU-tier MoE weights:** On unified-cache or PCIe systems where `GTT` trellis reads stall, placing overflow MoE layers in cached non-coherent host memory lets AVX-512 VNNI + `VPSHRDV` read at full DDR5 bandwidth instead of PCIe/uncached rates. Keep CPU threads equal to physical cores (avoiding SMT thrash) and skip speculative `MTP` depths `k >= 2` when CPU-tier fanout exceeds verify savings.
- **1-barrier Wave32-parallel `FWHT-128`:** Replace sequential per-lane `FWHT-128` loops inside quantized MoE mid-kernels with a 1-barrier Wave32-parallel butterfly (`+2%` decode, zero accuracy change).
- **Wire native `WMMA` grouped MoE into `T >= 8` prefill:** Routing `T >= 8` prompt tokens through an architecture's `gfx11` `WMMA` grouped MoE kernel instead of scalar `GEMV` cuts real 4K prompt processing time by `~8×`.
- **Zero-permanent-VRAM streamed vision tower for 500K-context coexistence:** When VRAM is packed tight for 500K+ KV caches, stream vision encoder layers one-by-one from `mmap` into a single reusable `~45 MiB` scratch arena during `encode_image()`, freeing it immediately so `0 MiB` of permanent VRAM is taken from LLM layers or KV.
