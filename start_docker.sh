#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"

if ! command -v docker >/dev/null 2>&1; then
  echo "docker 未安装" >&2
  exit 1
fi

if [ "${1:-}" = "stop" ]; then
  docker compose down
  exit 0
fi

if [ -n "${DISPLAY:-}" ] && command -v xhost >/dev/null 2>&1; then
  xhost +SI:localuser:root >/dev/null 2>&1 || true
fi

docker compose up -d --build
exec docker compose exec ros2 bash -lc \
  'source /opt/ros/jazzy/setup.bash; if [ -f /home/ws/install/setup.bash ]; then source /home/ws/install/setup.bash; fi; exec bash'
