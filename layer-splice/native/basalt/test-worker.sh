#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
basalt="${1:?usage: bash test-worker.sh /path/to/pinned/basalt}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
"${CC:-cc}" -std=gnu11 -O2 -c "$here/../lsp1.c" -o "$tmp/lsp1.o"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
    -I "$basalt/include" -I "$here/.." \
    "$here/worker.cpp" "$here/test_worker.cpp" "$tmp/lsp1.o" -o "$tmp/worker"
for width in 1 4; do
NEURALSPLICE_LSP1_VERIFY_WIDTH=$width PYTHONDONTWRITEBYTECODE=1 "${PYTHON:-python3}" "$here/parity_smoke.py" \
    --prompt-ids 1,2,3,1,2,3 --tokens 32 --startup-seconds 15 -- "$tmp/worker"
done
