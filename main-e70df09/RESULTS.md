# mormot2-ai main (e70df09) on the RX 9060 XT, with and without required subgroups of 32

Date: 2026-12-14. Qwen3-0.6B Q8_0, Vulkan, driver 26.11.2, Windows 11 x64, Delphi 13 Win64 builds.
mORMot2 `3a4443f9`, llama.cpp b12977, same model file and flags as [BENCHMARK.md](../BENCHMARK.md).

The patch is proposed in https://github.com/landrix/mormot2-ai/pull/6

## Throughput (tokens/s, median of 5, min-max)

| Test | v0.1.0 | main | main + sg32.patch | llama.cpp b12977 | patched / llama.cpp |
|---|---|---|---|---|---|
| pp512 | 3953.9 (3938.1-4028.0) | 4276.8 (4242.7-4306.0) | 12921.1 (12773.2-13048.9) | 14692.8 (14505.9-14886.8) | 0.88 |
| pp1024 | 4103.2 (4050.9-4172.8) | 4601.2 (4567.8-4652.5) | 13020.9 (12971.9-13171.6) | 14680.5 (14301.1-14733.2) | 0.89 |
| pp2048 | 3550.2 (3526.5-3564.5) | 3681.7 (3673.5-3692.5) | 12518.1 (12405.1-12585.5) | 14996.0 (12014.7-15166.4) | 0.83 |
| pp4096 | 2483.3 (2470.5-2491.3) | 2534.4 (2525.1-2540.0) | 11679.2 (11610.5-11706.6) | 15470.6 (15268.3-15579.5) | 0.75 |
| tg128 @ d0 | 258.7 (257.6-259.3) | 277.7 (276.4-278.1) | 277.3 (277.2-277.3) | 323.0 (321.4-324.8) | 0.86 |
| tg128 @ d512 | 274.1 (270.9-276.5) | 273.7 (273.3-275.4) | 261.9 (261.2-262.6) | 299.5 (298.5-300.7) | 0.87 |

Dedicated VRAM of the process, 512 + 128 tokens, 3 runs: v0.1.0 734.5-753.2 MiB, main 749.5, patched 781.5;
llama.cpp 1016.0 (pp512) and 1069.8 (tg128 @ d512).

## Why main keeps the old kernels here

The matrix kernels are created only when `SubgroupSize = 32`. This driver reports 64 by default, with
min 32, max 64, `subgroupSizeControl` and compute among the stages that may require a size.
`sg32.patch` requires 32 for the full-subgroup pipelines only. A device that already reports 32 takes the
same path as before (read in the code, not tested on one).

`llm-bench` prints "vulkan matrix units: 1" in both builds: it reports the device, not the product kernels.

## Switches on the patched build (tokens/s, median of 3)

| Switch | pp512 | pp2048 |
|---|---|---|
| default | 12789.8 | 12446.7 |
| LAI_VULKAN_COOPMAT=0 | 4269.1 | 3691.0 |
| LAI_FLASH_CM=0 | 8245.4 | 5571.5 |
| LAI_CM_SPLIT_GROUPS=0 | 14056.3 | 12866.6 |
| LAI_CHUNK_ROWS=256 | 11352.3 | 10353.4 |
| LAI_CHUNK_ROWS=512 | 12773.8 | 11382.8 |

## Follow-up runs (`results\diagnostic.csv`, median of 5 after one discarded pass)

- Split-K off: pp512 14,229 against 12,998; pp1024 13,533 against 13,070; pp4096 11,950 against 11,497.
- Decode at d512: 262.6 patched, 273.9 patched with `LAI_VULKAN_COOPMAT=0`, 274.1 on main.
  `LAI_FLASH_CM=0` gives 266.2 and split-K off 261.2, so neither explains it alone. Cause not found.

## Status

- Compiled: main and patched, Delphi Win64. FPC not built.
- Project tests: suite `infer` only. main 0 failed of 12,975 (133 skips); patched 0 failed of 13,467 (131 skips),
  with the coopmat and split-K tests running on the GPU. The full mORMot2 suite was not run.
- Token hashes are identical across v0.1.0, main and patched for each prompt size and token count.
- One GPU, one driver, one model. Do not compare with the RTX 5090 numbers of the forum.

## Files

`sg32.patch`, `run-compare.ps1`, `results\` (runs, summary, switches, vram, diagnostic, raw), `logs\`.
`switches.csv` holds 3 runs per switch.

In the published copy, user and machine names and local paths are masked (`<bench>`, `<bench-main>`, `<home>`, `<user>`, `<machine>`).

## Replay

1. Run `run-bench.ps1` in the parent folder once (it downloads and builds the v0.1.0 side).
2. Clone mormot2-ai at `e70df09` into `src\main` and `src\main-sg32` here, then run `git apply ..\..\sg32.patch` in the second one.
3. Set `MORMOT2_ROOT` to the parent's `src\mORMot2` and run `scripts\build-delphi-demos.ps1 -Demo infer\llm-bench.lpr` in both.
4. `.\run-compare.ps1 -GpuMatch '<part of your GPU name>'`
