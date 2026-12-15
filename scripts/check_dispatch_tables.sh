#!/usr/bin/env bash
# Dispatch-table parity guard.
#
# The GPU gemv, gemm, MoE-decode and MoE-prefill dispatch tables, plus the
# host-side mirror of the supported set used by the format preflight
# (gpu_gemv_type_supported in src/core/tensor_catalog.cpp), must all list
# the same 19 quant types in the same order. Extracts the ordered type
# tokens from each table and fails if any differs.
#
# Usage: check_dispatch_tables.sh [repo-root]   (default: script's parent)
set -euo pipefail

root="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Ordered tokens from a `case GgmlType::X: return ...table[N];` dispatch block.
table_types() {
    grep -E 'case GgmlType::[A-Za-z0-9_]+: return (&)?table\[' "$1" \
        | sed -E 's/.*case GgmlType::([A-Za-z0-9_]+):.*/\1/' \
        | tr '\n' ' '
}

# Ordered tokens from the host mirror function (bare `case GgmlType::X:`).
host_types() {
    awk '/^bool gpu_gemv_type_supported\(/{in_fn=1}
         in_fn && /case GgmlType::/ {print}
         in_fn && /^}/{exit}' "$1" \
        | sed -E 's/.*case GgmlType::([A-Za-z0-9_]+):.*/\1/' \
        | tr '\n' ' '
}

expected="F32 F16 BF16 Q8_0 IQ4_NL NVFP4 Q4_K Q5_K Q6_K IQ4_XS F8_E4M3 Q2_0 IQ2_S IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ1_S IQ1_M "
fail=0

check() {
    local label="$1" actual="$2"
    if [[ "$actual" != "$expected" ]]; then
        echo "FAIL: $label dispatch order differs" >&2
        echo "  expected: $expected" >&2
        echo "  actual:   $actual" >&2
        fail=1
    else
        echo "ok: $label"
    fi
}

check "gemv        (src/hip/kernels_gemv.hip)"        "$(table_types "$root/src/hip/kernels_gemv.hip")"
check "gemm        (src/hip/kernels_gemm.hip)"        "$(table_types "$root/src/hip/kernels_gemm.hip")"
check "moe decode  (src/hip/kernels_moe.hip)"         "$(table_types "$root/src/hip/kernels_moe.hip")"
check "moe prefill (src/hip/kernels_moe_prefill.hip)" "$(table_types "$root/src/hip/kernels_moe_prefill.hip")"
check "host mirror (src/core/tensor_catalog.cpp)"     "$(host_types  "$root/src/core/tensor_catalog.cpp")"

if [[ "$fail" != "0" ]]; then
    exit 1
fi
echo "check_dispatch_tables: all 5 tables agree (19 types, same order)"
