#!/usr/bin/env bash
# Kaggle pre-flight verification for the Ghassan AI engine.
# Run this at the top of your Kaggle notebook (with GPU T4 enabled) BEFORE training.
# Every check must pass. Exits non-zero on the first failure.
# No Python dependency: uses the engine binaries + nvidia-smi.
set -uo pipefail

echo "============================================================"
echo " Ghassan AI - Kaggle pre-flight verification"
echo "============================================================"

fail=0
check() {
    if "$@" >/dev/null 2>&1; then echo "  [OK]   $*"; else echo "  [FAIL] $*"; fail=1; fi
}
BIN=/workspace/ghassan_ai/build/bin

# 1) GPU present (use nvidia-smi, standard on Kaggle)
echo "[1/6] GPU detection"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "T4\|Tesla\|A100\|RTX"; then
    echo "  [OK]   GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
    echo "  [FAIL] No CUDA GPU detected - enable GPU T4 in notebook settings"
    fail=1
fi

# 2) Binaries present and executable
echo "[2/6] Binaries"
for exe in ghassan-ai gai_train gai_data gai_cpu_regression_test gai_cpu_core_test gai_cuda_attention_test gai_cuda_parity_test; do
    if [ -x "$BIN/$exe" ]; then echo "  [OK]   $exe"; else echo "  [FAIL] $exe missing"; fail=1; fi
done

# 3) CPU regression suites
echo "[3/6] CPU regression suites"
if "$BIN/gai_cpu_regression_test" 2>&1 | grep -q "all CPU regression tests passed"; then
    echo "  [OK]   CPU regression (attention edge cases)"
else
    echo "  [FAIL] CPU regression"; fail=1
fi
if "$BIN/gai_cpu_core_test" 2>&1 | grep -q "ALL EXTENDED CPU TESTS PASSED"; then
    echo "  [OK]   CPU core (dtype/RNG/math)"
else
    echo "  [FAIL] CPU core"; fail=1
fi

# 4) CUDA parity suites (run only when GPU is present)
echo "[4/6] CUDA parity suites"
ATT_OUT=$("$BIN/gai_cuda_attention_test" 2>&1)
if echo "$ATT_OUT" | grep -q "all tiled CUDA attention cases matched"; then
    echo "  [OK]   CUDA attention parity"
else
    echo "  [FAIL] CUDA attention parity"
    echo "  ---- test output ----"; echo "$ATT_OUT" | tail -20; echo "  ---------------------"
    fail=1
fi
PAR_OUT=$("$BIN/gai_cuda_parity_test" 2>&1)
if echo "$PAR_OUT" | grep -q "ALL CUDA PARITY TESTS PASSED"; then
    echo "  [OK]   CUDA gemm/rmsnorm parity"
else
    echo "  [FAIL] CUDA gemm/rmsnorm parity"
    echo "  ---- test output ----"; echo "$PAR_OUT" | tail -20; echo "  ---------------------"
    fail=1
fi

# 5) CLI smoke tests
echo "[5/6] CLI smoke tests"
check "$BIN/ghassan-ai" devices
check "$BIN/gai_train" --help
check "$BIN/gai_data" --help

# 6) VRAM headroom on T4 (16 GiB)
echo "[6/6] VRAM check"
if command -v nvidia-smi >/dev/null 2>&1; then
    free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    echo "  Free VRAM: ${free_mb} MiB"
    if [ "${free_mb:-0}" -gt 10000 ]; then
        echo "  [OK]   VRAM headroom"
    else
        echo "  [FAIL] Less than 10 GiB free - close other notebooks"; fail=1
    fi
else
    echo "  [FAIL] nvidia-smi unavailable"; fail=1
fi

echo "============================================================"
if [ "$fail" -eq 0 ]; then
    echo " RESULT: ALL CHECKS PASSED - ready for training"
else
    echo " RESULT: FAILED - do not start training"
fi
echo "============================================================"
exit "$fail"
