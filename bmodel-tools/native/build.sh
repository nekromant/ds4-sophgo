#!/usr/bin/env bash
# Build the file-backed allocator shim used by the low-memory combine.
#
# Usage: native/build.sh [output-directory]
# Default output: bmodel-tools/out/native
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${ROOT}/out/native}"
mkdir -p "${OUT}"

g++ -O2 -std=c++17 -fPIC -shared -pthread \
  "${ROOT}/native/file_backed_malloc.cpp" \
  -o "${OUT}/libfile_backed_malloc.so" -ldl

echo "built ${OUT}/libfile_backed_malloc.so"
