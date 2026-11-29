<#
.SYNOPSIS
    Build rdna2-pal-isa-bypass on Windows x64 (glslang + g++, optional ROCm comgr/hiprtc).
.EXAMPLE
    .\build.ps1
    .\build.ps1 -VulkanInclude "C:\VulkanSDK\1.4.304.0\Include" -Glslang "glslangValidator.exe"
#>
param(
    [string]$Glslang = "glslang",
    [string]$VulkanInclude = $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK "Include" } else { "" }),
    [string]$Cxx = "g++",
    [switch]$CompileRocm
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$OutDir = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== [1/3] Compiling SPIR-V Shaders ==="
& $Glslang -V --target-env vulkan1.3 (Join-Path $Root "shaders\template_dummy.comp") -o (Join-Path $OutDir "template_dummy.spv")
if ($LASTEXITCODE -ne 0) { exit 1 }
& $Glslang -V --target-env vulkan1.3 (Join-Path $Root "shaders\llpc_dp4a_gemm.comp") -o (Join-Path $OutDir "llpc_dp4a_gemm.spv")
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "=== [2/3] Compiling bench_isa_bypass.exe (zero static Vulkan/ROCm libs) ==="
$CxxArgs = @("-std=c++17", "-O2", "-DNDEBUG")
if ($VulkanInclude) { $CxxArgs += "-I$VulkanInclude" }
$CxxArgs += @(
    (Join-Path $Root "src\bench_isa_bypass.cpp"),
    "-o", (Join-Path $OutDir "bench_isa_bypass.exe"),
    "-static", "-static-libgcc", "-static-libstdc++"
)
& $Cxx @CxxArgs
if ($LASTEXITCODE -ne 0) { exit 1 }

Copy-Item (Join-Path $Root "src\pal_splice_gfx1031.py") $OutDir -Force
Copy-Item (Join-Path $Root "src\compile_gfx1031_isa.py") $OutDir -Force
Copy-Item (Join-Path $Root "src\parse_pal_elf.py") $OutDir -Force
Copy-Item (Join-Path $Root "src\dp4a_gemm_native_gfx1031.s") $OutDir -Force

if ($CompileRocm) {
    Write-Host "=== [3/3] Assembling native gfx1031 ISA + HIP HSACO via ROCm ==="
    python (Join-Path $OutDir "compile_gfx1031_isa.py")
    if ($LASTEXITCODE -ne 0) { exit 1 }
} else {
    Write-Host "=== [3/3] Skipped ROCm assembly (pass -CompileRocm with ROCM_BIN set to assemble from source) ==="
}

Write-Host "`nBuild complete! Run: .\build\bench_isa_bypass.exe"
