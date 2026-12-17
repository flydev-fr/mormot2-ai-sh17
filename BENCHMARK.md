# mormot2-ai v0.1.0 vs llama.cpp: Vulkan on an AMD Radeon RX 9060 XT

Update 2026-12-14: main (e70df09) with and without required subgroups of 32 is in [main-e70df09/RESULTS.md](main-e70df09/RESULTS.md).
Update 2026-12-17: main (cf77872) against the PR #6 build, on driver 26.12.1, is in [main-cf77872/RESULTS.md](main-cf77872/RESULTS.md).

Qwen3-0.6B Q8_0, one GGUF file for both engines, Windows 11 x64.
Measured on 2026-12-11. Everything here comes from `run-bench.ps1` in this folder, run once from start to end (`logs/run-bench-console.log`).

## Results

Median of 5 measured runs, one process per run, tokens/s. Min–max in brackets. Model load is outside every timed section.

| Scenario | mormot2-ai v0.1.0 (`llm-bench`, vulkan) | llama.cpp b12977 (`llama-bench`, Vulkan) | mormot2-ai / llama.cpp |
|---|---|---|---|
| pp512 (512 prompt tokens, empty context) | **3,928.6** (3,911.9 – 3,944.9) | **14,646.4** (14,566.0 – 15,378.1) | 0.27 |
| tg128@d512 (128 tokens after a 512-token context) | **277.7** (277.5 – 279.0) | **289.2** (288.1 – 307.7) | 0.96 |
| tg128@d0 (128 tokens, empty context) | **259.5** (258.3 – 261.6) | **325.2** (325.1 – 326.7) | 0.80 |

The ratios are given because both engines ran the same file on the same board, with every layer and the output head on Vulkan, an f16 KV cache on the device and the same token counts (checked below). The scenario differences that remain are listed under [Limits](#limits).

Peak dedicated VRAM, same Windows counters for both engines, 3 separate runs per command (not the timed runs), max over the 3:

| Command | Work done | mormot2-ai | llama.cpp |
|---|---|---|---|
| `llm-bench … 512 128 vulkan` / `llama-bench -p 0 -n 128 -d 512` | 512-token fill + 128 decode steps, context 640 | **734.5 MiB** | **1,069.8 MiB** |
| `llama-bench -p 512 -n 0` | 512-token prefill only | (inside the line above) | **1,016.0 MiB** |
| `llm-bench … 1 128 vulkan` / `llama-bench -p 0 -n 128 -d 0` | 128 decode steps | **669.0 MiB** (655.0 – 669.0) | **751.7 MiB** |

Scope: **per process** ("GPU Process Memory\Dedicated Usage" of the benchmark process, summed over its adapters). The whole-board delta ("GPU Adapter Memory\Dedicated Usage", peak minus the idle reading taken just before the start, all applications) gave the same values within 12 MiB (`results/vram.csv`). Idle board usage was about 1.76 GiB (desktop and other apps), not counted above.

## What was compared

| | mormot2-ai | llama.cpp |
|---|---|---|
| Version | tag `v0.1.0`, commit `8515e8c5d2a075cd3de4c76a798a3ee880a6cb65` | release `b12977`, commit `1579b02545274244eb159d204218d8dfab37baf0` = tag `v1.1.1` (latest non-prerelease, published 2026-12-04; `v1.1.1` has no binaries, `b12977` is the CI build of the same commit). The binary reports itself as `1.1.1-dev (build 12977, commit 1579b0254)` |
| Benchmark tool | `demos/infer/llm-bench.lpr` of the tag, mode `vulkan` (`TQwen3Vulkan`: the whole forward pass on the device) | `llama-bench.exe` of the release |
| Build | compiled here with the tag's own `scripts/build-delphi-demos.ps1 -Demo infer\llm-bench.lpr`: Delphi 13 `dcc64` 37.0, Win64, `-B -Q -GD`, RTL `lib\win64\release`, no `-$` switch (compiler defaults, optimisation on; `mormot.defines.inc` sets `{$R-}` `{$Q-}`). FPC is the project's reference compiler, but only FPC 3.2.2 i386 is installed here, so the documented Delphi Win64 path was used | official `llama-b12977-bin-win-vulkan-x64.zip` (Release, "built with Clang 22.1.8 for Windows x86_64"), not rebuilt. Its CMake flags are those of the upstream CI and were not re-checked |
| Dependency | mORMot2 commit `3a4443f95bf880537f9420d93ae471f14b487c7f` (the one the tag's `UPSTREAM_BASE` names as last tested), static objects from the mORMot2 `2.4-stable` release (`mormot2static.7z`) | ggml bundled in the release |
| Command | `llm-bench.exe <gguf> 512 128 vulkan` (pp512 and tg128@d512 in one process) and `llm-bench.exe <gguf> 1 128 vulkan` (tg128@d0) | `llama-bench.exe -m <gguf> -ngl 99 -fa on -b 2048 -ub 512 -ctk f16 -ctv f16 -r 1 -o jsonl` plus `-p 512 -n 0`, `-p 0 -n 128 -d 512` or `-p 0 -n 128 -d 0` |
| KV cache | f16 on the device (`KvF16` default, "KV cache in half floats: 1") | f16 on Vulkan0 |
| Attention | its own shaders (split keys 64, `attndec.comp` off on this board, as the tag sets it outside NVIDIA) | flash attention on (`-fa on`; `auto` resolved to `FLASH_ATTN_EXT` on this board) |
| Prefill batch | the 512 tokens in one `Forward` call | `-b 2048 -ub 512`: one micro-batch of 512 |
| Decode | greedy, one token per step, argmax on the host, never stops on EOS (the loop always runs 128 steps; the output says `decode: 128 tokens`) | `llama-bench` tg test, one token per step, no sampling, no EOS stop |
| Warm-up inside the process | one untimed prefill of the same prompt, then `Reset` (no prefix reuse) | `llama-bench`'s own warm-up run |

Hardware and software:

- GPU: AMD Radeon RX 9060 XT 16 GB, driver 32.0.32029.2010 (2026-11-18), Vulkan `driverInfo` 26.11.2 (LLPC), API 1.4.359 (`logs/vulkaninfo-summary.txt`)
- CPU: AMD Ryzen 9 9950X3D, OS: Windows 11 Pro 10.0.26300
- No driver or system setting was changed.

Model: `Qwen/Qwen3-0.6B-GGUF`, file `Qwen3-0.6B-Q8_0.gguf`, revision `23749fefcc72300e3a2ad315e1317431b06b590a`, 639,446,688 bytes,
**SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`** (equal to the Hugging Face LFS hash). Downloaded once to `models/`, the same path passed to both engines; the script checks the hash before every session.

## Protocol

1. Setup, checked: clone and commit check of both sources, SHA-256 check of every download (llama.cpp zip `7eb25d19…511f`, `mormot2static.7z` `217abb09…2b5b`, model), build with the tag script.
2. Evidence runs, not timed: a short text answer from each engine, one `llama-bench -v` per scenario, one `llm-bench` run with `LAI_VULKAN_PROFILE=1`.
3. One warm-up pass of all five commands, discarded.
4. Five measured passes. In each pass the five commands run one after the other, engines alternating (`native 512/128`, `llama pp512`, `llama tg128@d512`, `native 1/128`, `llama tg128@d0`). Never two processes at once.
5. Every child process is opted out of Windows power throttling (EcoQoS) with `SetProcessInformation`. `llm-bench` does this to itself, so the harness does it to `llama-bench` too. This is per process and temporary, not a system setting.
6. Each run is checked by the script: device name contains `Radeon RX 9060 XT` on both engines, 512 prompt tokens counted, 128 tokens decoded, `n_gpu_layers` 99 in the llama-bench JSON. A failed check stops the script.
7. VRAM: three more runs of each command, sampled every 50 ms. The peaks are the max over the three.

## Evidence (paths relative to this folder)

| What | Where |
|---|---|
| llama.cpp selects the RX 9060 XT | `logs/evidence/llama-*-verbose.txt`: `using device Vulkan0 (AMD Radeon RX 9060 XT)`; every `results/raw/*llama*.err.txt`: `ggml_vulkan: 0 = AMD Radeon RX 9060 XT (AMD proprietary driver) … matrix cores: KHR_coopmat` |
| llama.cpp offloads everything | `logs/evidence/llama-*-verbose.txt`: layers 0–28 `assigned to device Vulkan0`, `offloaded 29/29 layers to GPU`, `Vulkan0 model buffer size = 604.15 MiB`, `Vulkan0 KV buffer size`, `FLASH_ATTN_EXT`. Only `token_embd` stays on the host (`CPU_Mapped model buffer size = 157.65 MiB`), as usual for llama.cpp |
| mormot2-ai selects the RX 9060 XT | every `results/raw/*native*.out.txt`: `vulkan: AMD Radeon RX 9060 XT (type 2)` (type 2 = discrete GPU) |
| mormot2-ai runs the forward pass in GPU shaders | `logs/evidence/native-512-128-profile.txt`: per-shader GPU times (`linear`, `attention`, `qkrope`, `addnorm`, `swiglu`…) for the prefill (GPU 127.8 ms of the 130 ms phase) and the decode (GPU 456.5 ms of 556 ms). This run is slower because of the profiling, so it is not a timed run |
| Coherent output | `logs/evidence/mormot2ai-quickstart-vulkan.txt` (`llm-quickstart`, thinking off, a correct two-sentence answer); `logs/evidence/llamacpp-completion-vulkan.txt` (`llama-completion`, greedy, Qwen3's default thinking mode, coherent reasoning) |
| Raw results | `results/runs.csv` (every run, warm-up included), `results/summary.csv`, `results/vram.csv`, `results/vram-summary.csv`, `results/environment.json`, `results/raw/` (stdout/stderr of every process) |
| Build logs | `logs/build-llm-bench-delphi.log`, `logs/build-llm-quickstart-delphi.log` |
| First smoke tests (before the script) | `logs/smoke/` |
| Diagnostics outside the protocol | `logs/diagnostics/` (see limits, point 5) |

## Status

- **Compiled:** `llm-bench` and `llm-quickstart` of v0.1.0, Delphi 13 Win64, with the tag's script. Build OK, hints only.
- **Project tests run:** only the `infer` suite of the tag, Delphi Win64 (`scripts/run-delphi-tests.ps1 -Suite infer`): 0 failed out of 11,498 assertions, 27 s, **126 SKIP** for reference models not present in `vendor/models` (all Qwen3-0.6B-on-device checks included). Its Vulkan section ran on the RX 9060 XT. Logs: `logs/project-tests-delphi-infer.log`, `logs/project-tests-delphi-infer.tests.log`. The `mcp` and `llm` suites, the FPC suites and the full mORMot2 test suite were **not** run.
- **Benchmark measured:** the three scenarios above, 5 runs each per engine, plus VRAM.

## Limits

1. **Prompt content.** `llm-bench` encodes a German paragraph repeated and cut to exactly 512 ids. `llama-bench` uses its own synthetic tokens. For a dense model the compute does not depend on the token values, but the inputs are not identical.
2. **tg128@d0 is depth 1 on mormot2-ai.** `llm-bench` needs at least one prompt token, so its decode starts at position 1. `llama-bench -d 0` starts at 0.
3. **Decode work per step.** `llm-bench` reads the 151,936 logits back and takes the argmax on the host at every step. `llama-bench` also computes and copies the logits but does no sampling. A small cost on the mormot2-ai side.
4. **Different kernels by design.** llama.cpp uses flash attention and the board reports `KHR_coopmat` matrix cores. mormot2-ai uses its own shaders. I did not check which of these explains the 3.7× gap on pp512.
5. **Short timed sections.** A timed phase lasts about 35–500 ms. Two effects I did not explain:
   - mormot2-ai decodes faster after 512 tokens (277.7 t/s) than on an empty context (259.5 t/s), which is the opposite of what the attention cost predicts. With the shader profile on, the matrix-product time for the same 128 steps varied from 300 to 318 ms between runs (`logs/diagnostics/`). This points to the GPU clock state, but I did not measure clocks.
   - llama.cpp tg128@d512 is bimodal: four runs at 288–290 t/s, one at 307.7 (two of five in an earlier full run of the same script, whose results were replaced by this one). The median is on the low mode.
6. **Warm-up.** Each process does its own warm-up (see the table), plus one discarded pass of everything. `llm-bench` has no separate decode warm-up: its first decode steps are inside the timed decode.
7. **VRAM sampling.** 50 ms sampling can miss a short peak. In a validation pass before the final run (results not kept), the same `llm-bench … 512 128 vulkan` command peaked at 765.7 MiB once, against 734.5 MiB in all three final runs. The llama.cpp figures include its compute buffers (`Vulkan0 compute buffer size = 309.52 MiB` at context 768 for the d512 run); its context is allocated for `p + n + d` tokens up front.
8. **CPU threads.** `llama-bench` uses its default 16 threads, `llm-bench` its default pool (22 threads, used for loading). With everything on the GPU they only drive submission.
9. **Not comparable** with the RTX 5090 figures in the Synopse thread: other board, other driver, other tool settings.
10. **Masked logs.** In this shared copy, the benchmark folder path is replaced by `<bench>`, the user's home folder by `<home>`, the Windows user name by `<user>` and the machine name by `<machine>`. Nothing else was edited. The model, the downloads, the sources and the llama.cpp binaries are not included: `run-bench.ps1` downloads, checks and builds them again.

## Replay (e.g. Intel Arc B580)

Requirements: Windows x64, git, Delphi 13 (`dcc64` 37.0) for the build, a Vulkan driver, about 1.5 GB of disk. Then, in an empty folder holding `run-bench.ps1`:

```powershell
.\run-bench.ps1 -GpuMatch 'Arc'
```

`-GpuMatch` is a substring of the device name that both engines must report, otherwise the script stops. The script clones and checks every source, downloads and checks every file, builds, runs the evidence, the warm-up, five passes and the VRAM runs, and writes the files listed above. `-SkipSetup` reuses an existing setup, `-Runs` and `-VramRuns` change the counts, `-Dcc` points at another `dcc64.exe`.
