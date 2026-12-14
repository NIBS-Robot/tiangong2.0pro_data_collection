#!/usr/bin/env bash
set -e

echo "start_mpc.sh 已弃用，切换到 LQR。" >&2
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start_differential_ik.sh"
