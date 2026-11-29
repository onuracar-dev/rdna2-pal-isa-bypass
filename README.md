# RDNA 2 (`gfx1031`) Live `VK_KHR_pipeline_binary` PAL ELF ISA Bypass

[![Target GPU](https://img.shields.io/badge/GPU-AMD%20RX%206700%20XT%20(gfx1031)-ED1C24?style=flat-square&logo=amd)](https://www.amd.com/)
[![Vulkan](https://img.shields.io/badge/Vulkan-VK__KHR__pipeline__binary-AC162C?style=flat-square&logo=vulkan)](https://registry.khronos.org/vulkan/)
[![Peak Throughput](https://img.shields.io/badge/INT8%20DP4A-25.16%20TOPS-2EA043?style=flat-square)](#4-way-live-rx-6700-xt-benchmark)
[![vs ROCm HIP](https://img.shields.io/badge/vs%20ROCm%207.13%20HIP-1.47x%20Faster-0969DA?style=flat-square)](#cu-mode-vs-wgp-mode-microarchitecture-finding)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

> **Bypassing AMD's Windows Vulkan LLPC compiler completely — in pure user-space.**
>
> Assemble **hand-written RDNA 2 (`gfx1031`) AMDGPU ISA** (`v_dot4c_i32_i8`, `ds_read_b128`, `buffer_load_dwordx4`), splice the raw `2,060 B` machine code + `amdpal v3.6` MessagePack metadata directly into an Adrenalin 26.11.2 PAL ELF container, and import & execute it **live** inside Vulkan via `VK_KHR_pipeline_binary` — achieving **-43% fewer VGPRs (`64` vs `112`)**, **4.67× better DP4A/waitcnt ratio**, **`0` scratch spills**, **`25.16 TOPS`**, and **`1.47×` higher throughput than ROCm 7.13 HIP** on an **AMD Radeon RX 6700 XT**.

Created to resolve [onuracar-dev/dlss5-rdna2-dp4a#1](https://github.com/onuracar-dev/dlss5-rdna2-dp4a/issues/1) (custom `gfx1031` ISA compiler path for native RDNA 2 DLSS 5 Neural Rendering).

---

## How the `0xDEADBEEF` Sentinel PAL ELF Splice Works

To prove with **100% certainty** that AMD Adrenalin executes our hand-written machine code (with zero driver fallback to SPIR-V or cached LLPC code), we compile a tiny dummy shader whose **only** instruction is writing `0xDEADBEEF` to the output buffer:

```text
  shaders/template_dummy.comp (writes 0xDEADBEEF, 3 VGPR, 0 B LDS)
       │
       ▼  vkCreateComputePipelines(VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR)
       │  vkGetPipelineBinaryDataKHR(...)
  template_dummy.captured.elf (9,468 B AMDGPU PAL ELF64, e_flags=0x00000937, amdpal v3.6)
       │
       │  parse_pal_elf.py / pal_splice_gfx1031.py:
       │   1. Extract Set 0 SRD SGPR (s2) & user_sgprs (3) from .user_data_reg_map
       │   2. Replace .text with 2,060 B hand-written gfx1031 ISA (amd_comgr)
       │   3. Patch _amdgpu_cs_main symbol size in .symtab
       │   4. Re-encode MessagePack .note (preserving integer .registers keys 0x2e42..):
       │      .vgpr_count=64, .sgpr_count=48, .lds_size=12288, .scratch_en=false,
       │      .wgp_mode=0 (CU) or 1 (WGP), .checksum_value & .internal_pipeline_hash
       ▼
  native_dp4a_spliced.elf (11,296 B valid Adrenalin PAL ELF64)
       │
       ▼  vkCreatePipelineBinariesKHR(pKeysAndDataInfo)  --> rc = 0 (VK_SUCCESS!)
       │  vkCreateComputePipelines(VkPipelineBinaryInfoKHR) --> rc = 0 (VK_SUCCESS!)
       │  vkCmdDispatch(...) on RX 6700 XT
       ▼
  Live Hardware Verification:
   • template_dummy.spv        --> 128/128 elements == 0xDEADBEEF (3 VGPR, 0 B LDS)
   • native_dp4a_spliced.elf   --> 65,536/65,536 elements BIT-EXACT vs CPU INT32 ref
                                   0 mismatches | 0xDEADBEEF = 0 | 64 VGPR | 12,288 B LDS | 0 Scratch
```

---

## 3-Way `gfx1031` ISA Schedule Comparison

Target kernel: Hot DLSS 5 ViT INT8 DP4A GEMM (`32×64` workgroup tile, `K=64` double-buffered `12 KB` LDS, `128` threads Wave32, `4×4` register tile, `256` DP4As per `K=64` step):

| Backend / Compiler | Total Insts | DP4A Encoding | `ds_read` Ops | `s_waitcnt` Ops | **DP4A / `s_waitcnt`** | VGPRs | Scratch |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Vulkan LLPC** (`g_gemmproj.spv`) | 1,411 | 256× 8-byte `v_dot4_i32_i8 ... clamp` | 85 | 103 | `2.49` | `112–128` | `0` |
| **ROCm 7.13 `hiprtc`** (`gemm_dp4a.hip`) | 535 | 256× 4-byte `v_dot4c_i32_i8` | 32 (`ds_read_b128`) | 26 | `9.85` | `64` | `0` |
| **Hand-Written `gfx1031` PAL ISA (`amd_comgr`)** | **429 (`2,060 B`)** | **256× 4-byte `v_dot4c_i32_i8`** | **32 (`ds_read_b128`)** | **22** | **`11.64` (4.67× vs LLPC)** | **`64` (`-43%`)** | **`0`** |

- LLPC emits **8-byte VOP3P `v_dot4_i32_i8 ... clamp`** (due to `dotPacked4x8AccSatEXT` saturating semantics) and conservative `s_waitcnt` barriers (`103` total), inflating code size and register pressure (`112–128` VGPRs).
- Our hand-written `src/dp4a_gemm_native_gfx1031.s` uses **4-byte VOP2 `v_dot4c_i32_i8`** (half the instruction cache footprint), 128-bit `ds_read_b128` + software-pipelined `buffer_load_dwordx4` global prefetch, and only **64 VGPRs** (`-43%`).

---

## 4-Way Live RX 6700 XT Benchmark

Measured live on **AMD Radeon RX 6700 XT (`gfx1031`)**, Windows 11 x64, **Adrenalin 26.11.2**, Vulkan 1.4.315 (`BATCH=16` dispatches/submit to hold 2.5+ GHz boost clocks; independently reproduced by an automated audit):

| DLSS 5 ViT GEMM Shape | Vulkan LLPC (`112 VGPR`) | ROCm 7.13 Native HIP (`hsaco`, WGP) | **Spliced PAL ISA — CU (`wgp_mode=0`, `64 VGPR`)** | Spliced PAL ISA — WGP (`wgp_mode=1`, `64 VGPR`) |
| :--- | :---: | :---: | :---: | :---: |
| **QKV / Proj (`640×1024×1024`, 1.342 GOPs)** | `0.0561 ms` med (`0.0550` min) · `23.92 TOPS` | `0.0795 ms` med · `16.89 TOPS` (`0.71×`) | **`0.0558 ms` med (`0.0545` min) · `24.04 TOPS` (`1.01×` LLPC, `1.42×` HIP)** | `0.0693 ms` med · `19.36 TOPS` |
| **FFN Down (`640×1024×4096`, 5.369 GOPs)** | `0.2167 ms` med (`0.2145` min) · `24.77 TOPS` | `0.3135 ms` med · `17.12 TOPS` (`0.69×`) | **`0.2134 ms` med (`0.2113` min) · `25.16 TOPS` (`1.02×` LLPC, `1.47×` HIP)** | `0.2769 ms` med · `19.39 TOPS` |
| **Correctness (`65,536` checked elems)** | `0 mismatches` | `0 mismatches` | **`0 mismatches` (`0xDEADBEEF = 0`)** | **`0 mismatches` (`0xDEADBEEF = 0`)** |

### CU Mode vs WGP Mode Microarchitecture Finding

Flipping a **single metadata bit** (`.wgp_mode: false` vs `.wgp_mode: true`) on the **exact same `2,060 B` machine code** causes throughput on this 12 KB LDS DP4A GEMM to plunge from **`25.16 TOPS` -> `19.39 TOPS` (-23%)**!
- ROCm's HSA runtime dispatches compute kernels in **WGP mode** (`wgp_mode=1`) by default, exposing dual-CU shared LDS bank/arbitration contention (`17.12 TOPS`).
- Adrenalin's Vulkan PAL path dispatches in **CU mode** (`wgp_mode=0`), unlocking full per-CU LDS throughput and outperforming ROCm 7.13 HIP by **`1.47×–1.48×`** on identical hardware!

---

## Quick Start (Prebuilt Release — Zero Dependencies!)

1. Download **`rdna2-pal-isa-bypass-win64-v1.0.0.zip`** from [GitHub Releases](https://github.com/onuracar-dev/rdna2-pal-isa-bypass/releases).
2. Extract anywhere on Windows 10/11 with an **AMD RX 6700 / 6700 XT / 6750 XT (`gfx1031`)** and Adrenalin 24.x–26.x (`VK_KHR_pipeline_binary` support).
3. Open a terminal in the extracted folder and run:
   ```powershell
   .\bench_isa_bypass.exe
   ```
   - Automatically verifies `template_dummy.spv` (`128/128 == 0xDEADBEEF`), imports `native_dp4a_spliced.elf` (CU) & `native_dp4a_spliced_wgp.elf` (WGP) live via `VK_KHR_pipeline_binary`, prints `VK_AMD_shader_info` VGPR/SGPR/LDS/Scratch stats, checks bit-exactness against CPU INT32 reference, and benchmarks LLPC vs Spliced Native ISA CU vs WGP (plus ROCm HIP if `ROCM_BIN` / `HIP_PATH` is available!).

---

## Building & Splicing From Source

### Requirements
- Windows 10/11 x64, AMD RDNA 2 GPU (`gfx1031`), AMD Adrenalin driver supporting `VK_KHR_pipeline_binary`
- Vulkan SDK (`glslang` / `glslangValidator` + `Vulkan-Headers`), MinGW-w64 `g++` (C++17)
- *(Optional, only to re-assemble `dp4a_gemm_native_gfx1031.s` or compile `gemm_dp4a.hip`)*: Python 3.10+ and AMD ROCm Windows SDK (`amd_comgr*.dll` & `hiprtc*.dll` on `ROCM_BIN` or `HIP_PATH\bin`)

### Build & Run
```powershell
# 1. Build shaders + bench_isa_bypass.exe (no static Vulkan or ROCm libs needed!)
.\build.ps1

# 2. (Optional) Assemble native gfx1031 ISA + HIP HSACO via ROCm comgr/hiprtc
$env:ROCM_BIN = "C:\path\to\rocm\bin"
.\build.ps1 -CompileRocm

# 3. Run live capture -> splice -> VK_KHR_pipeline_binary import -> 4-way benchmark!
.\build\bench_isa_bypass.exe --resplice
```

### Inspecting Any Captured PAL ELF
```powershell
python src\parse_pal_elf.py build\template_dummy.captured.elf
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `src/dp4a_gemm_native_gfx1031.s` | Hand-written 429-instruction (`2,060 B`) `gfx1031` PAL ISA DP4A GEMM (`v_dot4c_i32_i8`, `ds_read_b128`, `64 VGPR`, `0` scratch) |
| `src/pal_splice_gfx1031.py` | Full ELF64 + MessagePack (int & str keys) PAL splicer for `amdpal v3.6` (`--wgp-mode 0\|1`, `--text <bin>`) |
| `src/parse_pal_elf.py` | Standalone AMDGPU PAL ELF64 & MessagePack metadata inspector |
| `src/compile_gfx1031_isa.py` | ROCm `amd_comgr` assembler + `hiprtc` compiler + 3-way ISA schedule analyzer |
| `src/bench_isa_bypass.cpp` | Standalone Vulkan + optional dynamic HIP live bypass proof & 4-way benchmark harness |
| `shaders/template_dummy.comp` | `0xDEADBEEF` sentinel shader proving zero driver fallback |
| `shaders/llpc_dp4a_gemm.comp` | Equivalent GLSL `dotPacked4x8AccSatEXT` reference compiled by Vulkan LLPC |
| `shaders/gemm_dp4a.hip` | Equivalent HIP `__builtin_amdgcn_sdot4` reference compiled by ROCm `hiprtc` |
| `build.ps1` | One-command Windows build script |

---

## Safety Notes

- **100% User-Space:** Zero driver edits, zero registry changes, zero kernel hooks — uses only standard Khronos `VK_KHR_pipeline_binary` + `VK_KHR_maintenance5`.
- **Anti-TDR & Low VRAM:** Every Vulkan/HIP submission completes in `< 5 ms` (`< 300 MB` VRAM).
- **Hardware Target:** The pre-spliced `.elf` binaries in Releases target **`gfx1031` (RX 6700 / 6700 XT / 6750 XT, `e_flags=0x00000937`)**. Other RDNA 2 SKUs (`gfx1030` RX 6800/6900, `gfx1032` RX 6600) should run with `--resplice` so the driver captures their exact local `e_flags` template ELF before splicing.

---

## License

Licensed under the [MIT License](LICENSE). Part of the native RDNA 2 neural rendering effort alongside [onuracar-dev/dlss5-rdna2-dp4a](https://github.com/onuracar-dev/dlss5-rdna2-dp4a).
