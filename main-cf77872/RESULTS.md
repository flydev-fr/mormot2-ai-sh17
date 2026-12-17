# mormot2-ai main (cf77872) against the PR #6 build, Vulkan on the RX 9060 XT

Date: 2026-12-17. Qwen3-0.6B Q8_0, Windows 11 x64, Delphi 13 Win64 builds, mORMot2 `3a4443f9`,
llama.cpp b12977, same model file and flags as [BENCHMARK.md](../BENCHMARK.md).

**The GPU driver changed since the earlier runs**: 26.12.1 (32.0.32031.5009) here, 26.11.2
(32.0.32029.2010) on 2026-12-11 and 2026-12-14. Every engine is faster with it, llama.cpp too, so
compare only within this page. The PR #6 build (e70df09 + `sg32.patch`, the same binary as in
[main-e70df09](../main-e70df09/RESULTS.md)) was measured again in the same session for that reason.

## Throughput (tokens/s, median of 5, min-max)

| Test | PR #6 build (e70df09) | main cf77872 | llama.cpp b12977 | main / llama.cpp |
|---|---|---|---|---|
| pp512 | 18163.1 (17399.6-18677.3) | 21763.2 (21684.8-22134.8) | 21494.2 (20973.4-21765.0) | 1.01 |
| pp1024 | 17209.5 (16872.4-17311.3) | 18726.1 (18473.1-18835.3) | 21013.8 (20966.9-21083.1) | 0.89 |
| pp2048 | 15033.1 (14719.6-15150.8) | 16296.0 (16091.5-16422.1) | 19594.3 (19109.7-19706.9) | 0.83 |
| pp4096 | 11972.1 (11711.6-12043.5) | 12793.2 (12530.5-12833.1) | 16653.3 (16602.5-16814.7) | 0.77 |
| tg128 @ d0 | 307.3 (303.6-311.5) | 305.5 (302.8-309.1) | 351.5 (349.7-354.7) | 0.87 |
| tg128 @ d512 | 281.8 (268.9-285.0) | 281.4 (276.1-282.7) | 318.3 (300.1-327.6) | 0.88 |

Dedicated VRAM of the process, 512 + 128 tokens, 3 runs: PR #6 build 781.7 MiB, main 813.7 MiB;
llama.cpp 1010.3-1016.3 (pp512) and 1070.1 (tg128 @ d512).

## Switches on main cf77872 (tokens/s, median of 5)

pp512 runs with 128 new tokens, so the same runs give the decode at depth 512.

| Switch | pp512 | pp2048 | tg128 @ d512 |
|---|---|---|---|
| default (`LAI_CM_SPLIT_GROUPS` 256) | 21933.8 | 16284.7 | 282.6 |
| LAI_CM_SPLIT_GROUPS=0 | 22565.0 | 16431.2 | 282.9 |
| LAI_CM_SPLIT_GROUPS=64 | 22470.9 | 16433.6 | 282.1 |
| LAI_CM_SPLIT_GROUPS=128 | 22672.9 | 16438.8 | 282.0 |
| LAI_CM_SPLIT_GROUPS=512 | 17576.4 | 15821.3 | 282.2 |
| LAI_FOLD_SUMS=0 | 21581.5 | 16042.6 | 282.2 |
| LAI_CM_HALF=0 | 20868.1 | 16104.0 | 282.7 |
| LAI_CHUNK_ROWS=512 | 22130.0 | 15852.4 | 282.4 |
| LAI_FLASH_CM=0 | 13145.7 | 5870.0 | 280.8 |
| LAI_COOPMAT=0 | 6817.5 | 6309.3 | 282.8 |
| LAI_VULKAN_COOPMAT=0 | 5684.5 | 3735.5 | 281.3 |

- The decode at depth 512 is the same with and without the matrix units (282.6 / 281.3), and the PR #6
  build gives 281.8. The 4 % gap seen on 2026-12-14 with driver 26.11.2 does not show with 26.12.1.
- Split-K: 0, 64 and 128 groups give 2.5-3.4 % more at pp512 and about 1 % at pp2048; 512 costs 20 % at pp512.

## Project tests

`run-delphi-tests.ps1 -Suite infer` (Delphi Win64, `LAI_REQUIRE_COOPMAT=1`), run twice, same result:
1 failed of 5,005 in "Infer vulkan", 152 skips (reference models not here).

    Half writing kernels match plain: #15 addnorm 2 x 2048 in groups of 64: the half floats

The floats of the -DXHALF build match the plain build bit for bit (the check before it passes); only the
half floats differ from those `tohalf.comp` makes of the same floats. The other row shapes and group sizes
pass. Cause not looked into. Logs: `logs\tests-main.detail.log`, `logs\tests-main-2.detail.log`.

## Status

- Compiled: main cf77872, Delphi Win64. FPC not built.
- Token hashes are identical between the PR #6 build and main for each prompt size, and the same as v0.1.0.
- One GPU, one model, driver 26.12.1. Do not compare with the RTX 5090 numbers of the forum.

## Files

`run-compare.ps1`, `results\` (runs, summary, switches, vram, raw), `logs\`.
In the published copy, user and machine names and local paths are masked (`<bench>`, `<bench-main>`,
`<bench-pr6>`, `<home>`, `<user>`, `<machine>`).

## Replay

1. Set up the v0.1.0 bench in the parent folder and the PR #6 build as in `../main-e70df09/RESULTS.md`.
2. Clone mormot2-ai at `cf77872` into `src\main` here, set `MORMOT2_ROOT` to the parent's `src\mORMot2`,
   run `scripts\build-delphi-demos.ps1 -Demo infer\llm-bench.lpr`.
3. `.\run-compare.ps1 -SwitchRuns 5 -GpuMatch '<part of your GPU name>'`
