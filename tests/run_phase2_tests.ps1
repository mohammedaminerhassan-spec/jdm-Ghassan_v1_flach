# Phase 2 regression test runner (local, standalone - no CMake, no CUDA).
# Run from the repository root: powershell -File tests/run_phase2_tests.ps1

$ErrorActionPreference = 'Continue'
$Tmp = $env:TEMP
$fail = 0

function Build-Run($name, [string[]]$sources) {
    $exe = Join-Path $Tmp "gai_$name.exe"
    $all = @('tests/test_' + $name + '.cpp') + $sources
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & g++ -std=c++20 -I. -Wall -Wextra -Wno-unused-parameter @all -o $exe 2>&1 |
        Where-Object { $_ -match 'error|warning' } | Select-Object -First 12
    if ($LASTEXITCODE -ne 0) {
        Write-Host "BUILD FAILED: $name" -ForegroundColor Red
        $script:fail++
        return
    }
    & $exe
    if ($LASTEXITCODE -ne 0) { $script:fail++ }
}

Write-Host "Phase 2 regression suite" -ForegroundColor Yellow
Write-Host "HEAD: $(git rev-parse --short HEAD)"

Build-Run 'chunking' @()
Build-Run 'gbin' @('training/dataloader.cpp', 'core/common.cpp')
Build-Run 'prompt_truncation' @('core/common.cpp')
Build-Run 'tokenizer_fingerprint' @('tokenizer/tokenizer.cpp', 'core/common.cpp', 'core/unicode.cpp')
Build-Run 'mamba_geometry' @('core/mamba_cpu.cpp', 'core/math_cpu.cpp', 'core/attn_cpu.cpp', 'core/moe_cpu.cpp', 'core/common.cpp')
Build-Run 'parquet_encoding' @()

Write-Host "`n================================" -ForegroundColor Yellow
if ($fail -eq 0) { Write-Host 'ALL TEST GROUPS PASSED' -ForegroundColor Green }
else { Write-Host "$fail TEST GROUP(S) FAILED" -ForegroundColor Red }
exit $fail
