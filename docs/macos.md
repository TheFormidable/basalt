# macOS (experimental)

This branch builds and runs Basalt on an Intel Mac with an NVIDIA Blackwell card. It is an unofficial port of upstream commit
`f570e79` (a little after 0.11.0): report its problems here, not to Basalt's author. macOS has no NVIDIA driver of its own;
the driver, the CUDA 12.9 libraries for macOS and the compiler wrapper come from
[xnu-nvg](https://github.com/TheFormidable/xnu-nvg), which is experimental too.

## What has been tried

One machine: macOS 15.8.3 on x86-64, a GeForce RTX 5050 (8 GB), 32 GB of RAM, clang 23.1.7, CUDA 12.9.

- Qwen4-35B-A3B (NVFP4) answers through the server and through `basalt-bench`, with the pack's DFlash 2 drafter.
- Speed with greedy sampling, 512 tokens, context 8192, median of three: 82.5 tok/s on the `conv` prompt, 157 on `struct`,
  81.7 on `prose`. Another session gave 69.5 on `prose`: expect that much spread.
- Memory: the run started with 20.3 GiB of RAM free and went down to 4.5 GiB.
- `gemma4` compiles and has not been run. No other model has been built or tried. A Mac with Apple silicon cannot use this.

- DeepSeek-V4.1-Flash (Unsloth 1214 UD-IQ1_S, 218 GiB pack) does **not** load on the 8 GB card, tried on macOS 26.7.5 on
  31 December 2026 after merging upstream `d7cbd834`. Its 6.01 GiB of dense tensors and the session leave 118 MiB free,
  and a long prompt chunk plus its 1 GiB margin asks for 2.4 to 3.7 GiB: `CUDA0 KV pool cannot back the first position`.
  A shorter context or a smaller `--vram-reserve-mib` does not change it. It needs `--kv fp8` or `fp16`, not `int8`.

## Known problems

- `dec_gdn_parity` and `gqa_attn_parity` fail, and so does `gdn_seg_split_parity` with the default flags. The last one passes
  with `-Xarch_device -ffp-contract=on` in `CMAKE_CUDA_FLAGS`, which also lowers the failures of the first; the speed did not
  change measurably. The frozen hashes of `gqa_attn_parity` were made with nvcc.
- The same greedy request can give different text from one run to the next.
- A one-shot `basalt --tokens-file` run does not use the DFlash 2 drafter (upstream code, not this port) and is several times
  slower than the server. Use the server.
- `mistral5` and `inkling2` still have kernels that declare a cluster shape clang ignores: they would read out of
  range. Do not run them from this build.
- After the merge of upstream `bfaaa75` (31 December 2026), `qwen4exp`, `gemma4` and `deepseek41` compile with clang 23.1.7 and
  CUDA 12.9 on Linux. That tree has not been built on macOS or run on a card.

## Build

Needs the xnu-nvg driver installed for running (not for building), Xcode's command line tools and CMake 3.24 or newer.
`setup` downloads several gigabytes.

```bash
git clone -b claude/nvga-24H241 https://github.com/TheFormidable/xnu-nvg
git clone -b macos-intel https://github.com/TheFormidable/basalt
NVG_CUDA_LLVM=23.1.7 xnu-nvg/tools/xnvg-cuda setup
eval "$(xnu-nvg/tools/xnvg-cuda env)"
xnu-nvg/tools/xnvg-cuda cmake -S basalt -B basalt/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  "-DBASALT_MODELS=qwen4exp;gemma4" -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_FLAGS=-DNVG_CUDA_CLUSTER_DIMS_AT_LAUNCH
xnu-nvg/tools/xnvg-cuda cmake --build basalt/build -j 4 --target basalt basalt-bench
```

clang 20 does not compile it. `NVG_CUDA_CLUSTER_DIMS_AT_LAUNCH` tells newer xnu-nvg wrappers that the cluster shape is given at
launch. The runs above used xnu-nvg `526102af`; its later floating-point flags have not been tried with Basalt.

## Run

From the `basalt` folder, with a Python 3.12 that has the packages of `pyproject.toml` (`uv sync` has not been tried on macOS):

```bash
../xnu-nvg/tools/xnvg-cuda gpu -t 3600 python -m serve.server --port 8080 --model MODEL.basalt --engine-bin bin/basalt \
  --gpu 0 --kv int8 --vram-reserve-mib 700 --max-context 8192
```

`gpu` takes the card's lock and stops the program after `-t` seconds. Save your work first: the model pins many gigabytes of RAM,
and xnu-nvg releases without its fast pinning fix could freeze the desktop session for a minute.

## Changes from upstream

Basalt's own license is MIT ([LICENSE](../LICENSE)); parts are under the Apache License 2.0 and others
([THIRD_PARTY_LICENSES](../THIRD_PARTY_LICENSES)). Both files are unchanged. These are the files modified or added.

Files with code from Apache-2.0 projects, or written after one; each says so at its top. They pick the CUDA 12 form of a call, or
write device code in a form clang takes:

- `include/basalt/kernels/fp8_tma/common.cuh`
- `include/basalt/kernels/fp8_tma/fp8_gemm.cuh`
- `src/kernels/cuda/window_gemm.cuh`
- `src/models/mistral5/kernels/bench_mma_peak.cu`
- `src/models/mistral5/kernels/sdsa.cu`
- `src/prefill/fp4_dense.cu`
- `src/prefill/fp8_gemm.cu`
- `src/prefill/moe_fp4_common.cuh`

The cluster shape given at launch, since clang ignores `__cluster_dims__` for NVIDIA targets:

- `include/basalt/kernels/pdl.hpp`
- `src/kernels/cuda/dense_ops.cu`
- `src/kernels/cuda/gdn_window.cu`
- `src/models/qwen4exp/kernels/hc8_gr.cu`

Other device and CUDA code, for the same reasons as the first list:

- `include/basalt/prefill/cpu_rows.hpp`
- `src/models/museglimmer/kernels/stq_prompt_mxfp8.cu`
- `src/models/qwen4exp/decode/mtp/conditional.cpp`
- `src/models/qwen4exp/decode/verify/diagnostics.cpp`
- `src/models/qwen4exp/kernels/dec_moe_host.cuh`
- `src/models/qwen4exp/kernels/pk_moe.cu`
- `src/models/qwen4exp/kernels/q80_vhead.cu`
- `src/prefill/moe_mxfp8.cu`
- `src/prefill/mx8_dense.cu`

macOS bodies of the platform layer, and gaps of libc++:

- `src/models/qwen4exp/prefill/layout.cpp`
- `src/platform/cpu.cpp`
- `src/platform/cpu_macos.hpp`
- `src/platform/cublas_library.cpp`
- `src/platform/direct_file_posix.cpp`
- `src/platform/dynlib.cpp`
- `src/platform/file.cpp`
- `src/platform/macos_compat.hpp`
- `src/platform/memory.cpp`
- `src/platform/memory_advise.cpp`
- `src/platform/memory_available.cpp`
- `src/platform/memory_internal.hpp`
- `src/platform/process.cpp`
- `src/platform/shared_memory.cpp`
- `src/platform/system.cpp`
- `src/program/bench_options.cpp`
- `src/program/serve/state.hpp`

The build:

- `CMakeLists.txt`
- `cmake/core_libs.cmake`
- `cmake/cublas.cmake`
- `cmake/requirements.cmake`
- `tools/vision/CMakeLists.txt`

Tests:

- `tests/kernels/gdn_seg_split_parity.cpp`
- `tests/kernels/gqa_attn_parity_window.cpp`
- `tests/models/qwen4exp/kernels/mtp_rows_parity.cpp`
- `tests/platform/memory_thp_test.cpp`
- `tests/platform/system_test.cpp`

Documentation: this page, and the links to it in `README.md` and `docs/platforms.md`.
