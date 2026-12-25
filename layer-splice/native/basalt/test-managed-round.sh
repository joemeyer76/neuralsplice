#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
binary="$(mktemp)"
trap 'rm -f -- "$binary"' EXIT
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Wpedantic -Werror \
  "$here/test_managed_round.cpp" -o "$binary"
"$binary"
