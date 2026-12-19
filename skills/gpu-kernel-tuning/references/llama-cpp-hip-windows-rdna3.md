# llama.cpp HIP on Windows (RDNA 3) and DFlash2 verify-cap / LDS patch evaluation

Worked example: Muse-Glimmer 1.5 30B on a Radeon RX 7900 XT 20 GB (gfx1100, Windows 11): two GGUFs (Unsloth
UD-Q4_K_XL 15.69 GB, AtomicChat Uncensored IQ4_XS 15.22 GB) sharing one DFlash Q4_K_M drafter, llama.cpp
5ab4f0a8f (DFlash2 code identical to 075e6c75d), ROCm 7.14 wheel SDK (TheRock layout), Visual Studio 2022 Build Tools.
Reference recipe under test: 7900-xtx (Linux, 7900 XTX, gfx1100): `--spec-type draft-dflash2 --spec-draft-n-max 15`,
`GLIMMER_VERIFY_CAP=7` (prefix.patch in common/speculative.cpp truncates the lattice loop to cap+1 tokens), and an
RDNA3 mmq-few shared-memory halving (lds.patch in ggml-cuda/mmq-few.cu). Reported 134.8 tok/s on a code prompt
(visible tokens only).

## Build llama.cpp HIP on Windows from the ROCm wheel SDK

- Use **VS 2022 Build Tools (MSVC 14.44)** with clang 23 HIP. VS 18 Build Tools (MSVC 14.51) fails in
  `__clang_cuda_math_forward_declares.h`: `isgreater`/`isless` cannot overload the `__host__ __device__`
  declaration from `<cmath>`.
- Environment: `HIP_PATH=ROCM_PATH=<site-packages>\_rocm_sdk_devel`,
  `HIP_DEVICE_LIB_PATH=<...>\lib\llvm\amdgcn\bitcode`, `HIP_PLATFORM=amd`, `LLVM_PATH=<...>\lib\llvm`;
  `PATH = devel\bin; devel\lib\llvm\bin; core\bin`.
- Configure/build:
  `cmake -G Ninja -S <llama.cpp> -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="%SDK%;%SDK%\lib\cmake"
  -DCMAKE_C_COMPILER="%SDK%\lib\llvm\bin\clang.exe" -DCMAKE_CXX_COMPILER="%SDK%\lib\llvm\bin\clang++.exe"
  -DHIP_PATH="%SDK%" -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF`
  then `ninja llama-server llama-bench test-backend-ops`. 380 targets, about 4 minutes; `ggml-hip.dll` ~130 MB
  (the all-arch prebuilt is ~2 GB).
- Running needs `_rocm_sdk_devel\bin`, `_rocm_sdk_libraries\bin` (rocblas/hipblas) and `_rocm_sdk_core\bin`
  (amdhip64_7/amd_comgr) on PATH. Only the compiled arch gets kernels: another device (e.g. gfx1151 iGPU) fails with
  `ROCm error: invalid kernel file` in test-backend-ops/server. Build `-DGPU_TARGETS="gfx1100;gfx1151"` if both are needed.
- `GGML_HIP_PM4` (seen in some Linux recipes) does not exist in 5ab4f0a8f or 075e6c75d.

## Verify-cap and LDS patches: measured result

Warm 256-token `/completion` bench, median of 3, tok/s (RX 7900 XT, ctx 8192):

| model / backend | config | tok/s |
| --- | --- | ---: |
| Unsloth / Vulkan tuned | draft-dflash 12 (baseline) | 85.8 |
| Unsloth / Vulkan tuned | draft-dflash2 15 | 76.0 |
| Unsloth / ROCm prebuilt | draft-dflash 11 | 87.1 |
| Unsloth / ROCm prebuilt | draft-dflash2 15 / 7 | 83.5 / 86.1 |
| AtomicChat / Vulkan tuned | draft-dflash 12 | 70.6 |
| AtomicChat / Vulkan tuned | draft-dflash2 15 | 79.8 |
| AtomicChat / ROCm prebuilt | draft-dflash 4 (width 4) / 11 | 77.1 / 75.7 |
| AtomicChat / ROCm prebuilt | draft-dflash2 15 / 11 / 7 | 83.4 / 75.9 / 79.1 |

Patch A/B on rebuilt binaries:

- Vulkan rebuilt with prefix.patch, `GLIMMER_VERIFY_CAP`: AtomicChat d2 n15 cap0 79.7 -> cap7 **57.4** -> cap11 76.7;
  Unsloth cap0 76.2 -> cap7 **69.1**. The cap is a large regression on Vulkan.
- Windows HIP source build with **both** patches: AtomicChat cap0 83.5, cap7 78.5, cap5 78.7, cap9 77.0;
  Unsloth cap0 83.0, cap7 87.8 (vs prebuilt draft-dflash n11 87.1). lds.patch alone: 83.5 vs prebuilt 83.4, no
  measurable change. The cap only helps one model over cap0 and does not beat the existing draft width.

## Workload mix and metrics

Reference-style chat benchmark (`/v1/chat/completions`, streaming, thinking off, reasoning_effort low, max_tokens 2048;
visible = rate between first and last visible content delta after /tokenize; effective = visible tokens / wall):

| model / config | code vis / eff | story vis / eff | B-tree vis / eff |
| --- | --- | --- | --- |
| Unsloth ROCm d1 n11 (existing) | 129.3 / 107.8 | 40.2 / 35.4 | 63.3 / 59.2 |
| Unsloth HIP d2 n15 cap7 (repo recipe) | 116.1 / 105.4 | 43.3 / 37.7 | 72.6 / 68.3 |
| AtomicChat ROCm d1 n4 (existing) | 101.3 / 90.3 | 48.5 / 41.9 | 70.2 / 63.3 |
| AtomicChat HIP d2 n15 cap0 | 127.3 / 108.1 | 33.8 / 29.4 | 53.2 / 48.8 |
| Reference repo (Linux 7900 XTX) | 134.8 / 127.2 | 47.2 / 43.4 | 77.6 / 69.7 |

- dflash2 n15 is a code-workload trade-off: +25% visible on code, 15-30% slower on story/technical prompts.
- The 134.8 tok/s headline is a code-prompt `visible_tps` on a 7900 XTX; the existing Windows ROCm config with
  draft-dflash n11 already reaches 129.3 visible / 107.8 effective on the same prompt. Rebuilding was not needed for it.
- Report both visible and effective tokens/s, the prompt class, and reasoning-token counts separately; raw `/completion`
  token tests and chat-template runs are not comparable.

## Correctness gates

- `test-backend-ops -o MUL_MAT -p 'type_a=(q4_K|iq4_XS)'` on the built ROCm device: 158/158 passed (few-column WMMA patch included).
- Greedy 128-token raw-prompt MD5 unchanged across prebuilt plain, HIP plain, HIP dflash2 cap0, HIP dflash2 cap7 and
  prebuilt dflash2 n15: identical for both GGUFs. The verify cap and lds patch do not change greedy output.
