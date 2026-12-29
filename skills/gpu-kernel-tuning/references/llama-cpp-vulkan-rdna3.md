# llama.cpp Vulkan on RDNA 3: dense Q4_K prefill, decode and speculative verify

Worked example: dense 30B hybrid-attention GGUF (52 layers, 13 global + 39 sliding-window, hidden 6656, FFN 19968, 32 Q / 2 KV heads, head_dim 128, vocab 202048, all matmuls Q4_K, 15.69 GB UD-Q4_K_XL), llama.cpp b13501 source, Radeon RX 7900 XT (84 CU, 20 GB GDDR6, 96 MB Infinity Cache), AMD proprietary Vulkan driver 32.0.32031.5009 on Windows 11. Results: prefill 687 -> 855 tok/s (+24.9%), speculative DFlash 50 -> 90.5 tok/s warm, plain decode ~41-42 tok/s (unchanged).

## Ceiling first

- Decode is bandwidth bound: 15.686 GB streamed per token / 752 GB/s effective packed-weight matvec = 20.86 ms = 47.9 tok/s (800 GB/s nominal 51.0; 769 GB/s HIP read 49.0). Plain 42.05 tok/s = **88 % of the effective ceiling**. The remaining ~2.5-3 ms/token is non-matvec dispatch/norm/attention. `GGML_VK_DISABLE_FUSION=1` lost 1.4 %; runtime codegen epilogues only gave ~2 % decode while adding ~5 min first-run JIT. No safe lever found; say so after honest attempts.
- Prefill is compute bound: 2 x 27.85 G params ~= 55.7 GFLOP/token; 855 tok/s = 47.6 TFLOPS = 46 % of nominal fp16 103.2 TFLOPS, 86 % of ROCm HIP's 55.4 TFLOPS (994 tok/s). Q4_K prefill runs the cm1 int8 cooperative-matrix path (dequant weights to int8 in shared memory, int8 WMMA, FP32 accumulate + scales).
- Microbenchmark caveat: `test-backend-ops perf` on q4_K MUL_MAT m=4096 k=14336 n=512 tracked the full-model direction (34.40 -> 41.42 TFLOPS, +20.4 %), but n=1 fits the 96 MB Infinity Cache (24 us / 4.9 TF) and is NOT a VRAM-bandwidth measure.
- `llama-bench` pp/tg is deterministic. Same-session alternating A/B on tg128 (`-r 5`): tuned 40.96 / 40.98 vs stock 40.97 / 41.02 tok/s -> the shader + narrow tiles leave plain decode unchanged. The stock 42.05 recorded in another session was GPU-state drift, not a gain; state "decode unchanged" plainly.

## Where the prefill gain was (upstream PRs, mid-Dec 2026)

1. **PR #34507 (issue #34078): narrow-N cm1 int8 MMQ tiles.** `cm1_create_mmq` only had 32x32 / 64x64 tiles, so a speculative verify batch of 9-16 columns ran a 32-column tile with more than half wasted (batch 13 fell to ~45 tok/s while batch 8 ran ~76). Add `add_narrow_n_cm1_mmq_tile`: 16x16 for N<=16, 64x32 for 17<=N<=32, with the shared-memory support check, called only when `!key.mul_mat_id && !tc.empty()`. N=1..8 (matvec path) and N=512 unaffected. After the shader fix below, n_max=9..13 reached ~87-90 tok/s.
2. **PR #32395 (draft; part 1 #32528 already merged in base): load-only A prefetch for cm1 int8 MMQ**, closing the AMD shader-compiler (LLPC vs ROCm hipcc) gap. Replaced `vulkan-shaders/mul_mmq_cm1.comp` + `mul_mmq_cm1_funcs.glsl` (load-only A prefetch, aligned dword A loads, K-quant decode at LDS store, inline L2 tile scheduling); keep the tree's `layout (constant_id = 12) const bool USE_MAGIC_BIAS = true;` if the PR file uses a #define there. Required cpp hunks: `ggml_vk_matmul_cm1_int_shmem_support` (drop kscales2, add Q3_K/Q6_K to the break group, NVFP4 has_kvalues only, always `BM*BK_STEP*2*sizeof(float)` for A scales) and a tight 4-byte-aligned `x_range` = `min(ggml_vk_align_size(ggml_nbytes(src0), 4), d_X->size - x_buf_offset)` in `ggml_vk_mul_mat_q_f16` and `ggml_vk_mul_mat_id_q_f16` so the dword A loads stay in bounds. Result: 687 -> 855 tok/s pp512, microbench 34.4 -> 41.4 TFLOPS.
3. Checked and not applied: #29679 (4-row MMVQ at 8 cols; the 5-7 column cliff was not reproducible on driver 32.0.32031.5009), #33241/#32466 q_in_regs (already off for AMD proprietary; head_dim 128 disables it on discrete RDNA 3), #35074 FA flip/q_in_regs re-enable (needs F16/BF16 KV; Studio uses q8_0 KV), #33836/#34421 sparse prefill (Qwen QSA only), #35102 small-K matmul (not this model).

## Knobs tested (llama-bench p512,p2048 n64 r1, codegen off, RX 7900 XT)

| change | pp512 | pp2048 | tg64 | verdict |
| --- | ---: | ---: | ---: | --- |
| baseline tuned (codegen off) | 684.6 | 671.0 | 41.03 | reference |
| codegen on (5-min JIT startup) | 686.2 | 671.8 | 41.90 | +2 % tg only; keep off |
| `GGML_VK_DISABLE_FUSION=1` | 674.9 | 660.4 | 40.04 | drop |
| `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | 687.8 | 672.2 | 40.86 | neutral |
| `GGML_VK_MMVQ_ROWS=2` / `=4` | 685.9 / 684.7 | 670.7 / 670.6 | 40.64 / 39.94 | default rows best |
| `-ub 256` | 653.2 | 634.6 | 41.03 | drop |
| `-ub 1024` | 686.1 | 692.4 | 41.05 | +1.6 % deep prefill only; keep 512 when VRAM is tight |
| `-fa off` | 677.8 | 656.1 | 40.77 | keep `-fa on` |
| `mul_mat_vec_max_cols` 8 -> 16 | - | - | - | n_max=8 73.4 vs n_max=9 narrow-tile 88.5; reverted to 8 |

## Traps

- **Runtime shaderc codegen is a startup and variance trap.** A source build without glslc compiles shader modules at runtime (first `llama-bench` run ~5 min). Set `GGML_VK_DISABLE_CODEGEN=1`: starts in ~20 s, stable speculative timings, pp/tg unchanged within noise (codegen on 686/672/41.9 vs off 685/671/41.0). The in-memory pipeline cache is not persisted to disk.
- **MSVC build + draft model crashes with default memory fit** (0xC0000005 in `common_fit_params`): pass `-fit off`.
- **Re-sweep the draft length after fixing verify GEMM tiles.** Tuned Vulkan n_max: 7 -> 75.8, 8 -> 86.5, 9 -> 88.5, 12 -> 90.5 (best; also best on a second lower-acceptance prompt: 60.9 vs 57.0 at n=11), 13 -> 87.0, 14 -> 79.3, 15 -> 80.3 tok/s. Stock b13494 must NOT use n_max=12 (batch 13 -> 45.7). ROCm prebuilt best is n_max=11 (92.8). Always pair the depth with the build.
- **Warm up speculative servers and report acceptance.** The first measured rep is often 5-15 % faster than later reps; take the median of >= 3 warm requests and record acceptance counts (e.g. 195/410 vs 190/451). A cold ROCm+DFlash run showed 48.9 tok/s while warm ROCm is ~90-93.
- ROCm prebuilt on the same card: prefill 980-994 (55.4 TF) and warm DFlash 90-93, but plain decode 38.5 vs 42 on Vulkan. Neither backend wins everything; say which metric each one wins.

## Build recipe (Windows, MSVC, Vulkan)

- Clone llama.cpp, apply the two patches, configure CMake + Ninja with VS 2022/2026 BuildTools (`vcvars64.bat`), Vulkan-Headers and a `vulkan-1.lib` generated from `C:\Windows\System32\vulkan-1.dll` (`dumpbin /exports` -> `.def` -> `lib /def:... /machine:x64`); shaderc is fetched by CMake. Targets: `llama-server llama-bench test-backend-ops`, options `-DGGML_VULKAN=ON -DGGML_VULKAN_RUN_TESTS=ON`. Build in the background with a log; never build while benchmarking on the target GPU.

## Correctness gate

- `GGML_VK_DISABLE_CODEGEN=1 test-backend-ops.exe test -b Vulkan1 -o MUL_MAT -p type_a=q4_K` -> 137/137 OK on the tuned shader (exercises both narrow and wide tiles).
- Full-model greedy: 128-token `/completion` temperature 0 seed 1, content MD5 stock vs tuned for plain and speculative paths, plus speculative vs plain. Here tuned matched stock (`9899e101a4db244984fe132b95def012`) for plain and DFlash n_max=12, and DFlash matched plain.
- Use >= 128 tokens and both decode paths: the patch changes the verify batch (N 9-16) and the wide tile (N 512), which short plain-only checks may not touch.

## Diagnostic path

- `test-backend-ops perf` on the Q4_K matmul shape gives direction in seconds; confirm with full-model `llama-bench` pp512/pp2048 and a warm speculative server bench before believing it.
- Prefill time sits in the cm1 int8 MMQ path; decode in the RDNA 3/4 q8_1 matvec pipeline. Speculative draft amortizes the decode weight read, so its ceiling is target verify cost per accepted token, not bandwidth.

## What was not tested / left open

- Tuning a custom ROCm/HIP build for decode. Studio can select the existing ROCm or Vulkan build.
- A persistent disk Vulkan pipeline cache or bundled glslc to get codegen fusion without runtime JIT.
- `-ub 1024` with vision + DFlash at 131k (VRAM not verified); only text-only deep prefill.
- Plain decode above 42 tok/s: the gap is ~2.5-3 ms/token of non-matvec overhead; no exact-safe lever found.

## Fine-tuned Muse IQ4_XS checkpoints

- Pin the repository revision and verify file size and SHA-256 before benchmarking. If the checkpoint download stalls, close your own downloader before reading the partial length. Verify each bounded HTTP Content-Range and the final full-file digest.
- Treat a fine-tune or a quantization change as its own target. An accepted Muse model architecture and a working base DFlash2 checkpoint establish functional compatibility. Re-run width 0, 1, and the base recipe with the same prompts, projector, allocation, KV type, sampling and batching on each backend. Identical ordinary GGUF metadata cannot guarantee draft acceptance or greedy parity.
- Run a real image request with draft enabled at the target allocation. An unchanged projector can have several precisions with different memory costs. Check the actual image answer, then report allocated context and actual prompt length separately.
- Compare server-native timings through the app or agent relay with the timings displayed on the dashboard. Count input and output tokens from backend fields, and use cache progress to distinguish newly processed tokens from input tokens. Discard samples from a replaced engine. Don’t use wall time, SSE chunk count, or a loosely matched log line as a substitute for GPU generation rate.
- Record raw `/completion` token tests and real `/v1/chat/completions` runs separately. The chat template, reasoning, prompt length, draft hit rate, and vision processing all affect observed latency.
