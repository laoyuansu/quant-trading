#!/usr/bin/env bash
# 把 AO 工作区里的 data / outputs / .venv 指向主检出（junction，无需管理员权限）。
#
# 为什么需要：这些目录合计约 10G，且 data/outputs 由所有会话共享同一份真实数据。
# 每个 worker 工作区单独复制一份既浪费磁盘也会让研究结果分叉。
#
# 幂等：已经是正确 junction 就跳过；是实体目录（git 检出的空壳）就删掉重建。
# 用法：在 AO 工作区根目录执行  bash scripts/link_shared_dirs.sh
set -euo pipefail

ROOT="${1:-D:/AI-Workspace/Shared/Projects/量化炒股}"

for name in data outputs .venv; do
  src="$ROOT/$name"
  if [ ! -d "$src" ]; then
    echo "SKIP $name: 主检出里不存在 $src" >&2
    continue
  fi
  # 已经是 junction 且内容可读，什么都不做
  if [ -d "$name" ] && [ -n "$(ls -A "$name" 2>/dev/null)" ]; then
    if [ -e "$name/Scripts/python.exe" ] || [ -e "$name/market" ] || [ -e "$name/paper" ] || [ -e "$name/bars" ]; then
      echo "OK   $name: 已有内容，跳过"
      continue
    fi
  fi
  if [ -e "$name" ]; then
    rm -rf "$name"
  fi
  cmd //c mklink /J "$(cygpath -w "$name" 2>/dev/null || echo "$name")" "$(cygpath -w "$src" 2>/dev/null || echo "$src")" >/dev/null
  echo "LINK $name -> $src"
done
