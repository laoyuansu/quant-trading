#!/usr/bin/env bash
# 把 AO 工作区里的 data / outputs / .venv 指向主检出（junction，无需管理员权限）。
#
# 为什么需要：这些目录合计约 10G，且 data/outputs 由所有会话共享同一份真实数据。
# 每个 worker 工作区单独复制一份既浪费磁盘也会让研究结果分叉。
#
# 幂等：已经是 junction 就跳过；是实体目录（git 检出的空壳）就删掉重建。
# 实现走 PowerShell：Git Bash 的 MSYS 会把 mklink 的 /J 当成路径重写，导致失败。
#
# 用法：在 AO 工作区根目录执行  bash scripts/link_shared_dirs.sh [主检出路径]
set -uo pipefail

ROOT="${1:-D:/AI-Workspace/Shared/Projects/量化炒股}"

if [ ! -d "$ROOT" ]; then
  echo "ERROR 主检出不存在: $ROOT" >&2
  exit 1
fi

win_root="$(cygpath -w "$ROOT" 2>/dev/null || echo "$ROOT")"
win_cwd="$(cygpath -w "$PWD" 2>/dev/null || echo "$PWD")"

powershell -NoProfile -Command "
Set-Location -LiteralPath '$win_cwd'
\$root = '$win_root'
foreach (\$n in 'data','outputs','.venv') {
  \$target = Join-Path \$root \$n
  if (-not (Test-Path -LiteralPath \$target)) { Write-Output ('SKIP ' + \$n + ': 主检出缺 ' + \$target); continue }
  if (Test-Path -LiteralPath \$n) {
    \$item = Get-Item -LiteralPath \$n -Force
    if (\$item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
      Write-Output ('OK   ' + \$n + ': 已是链接')
      continue
    }
    Remove-Item -LiteralPath \$n -Recurse -Force
  }
  cmd /c mklink /J \$n \$target | Out-Null
  if (\$LASTEXITCODE -eq 0) { Write-Output ('LINK ' + \$n + ' -> ' + \$target) }
  else { Write-Output ('FAIL ' + \$n) }
}
" 2>&1

echo "---"
for name in data outputs .venv; do
  if [ -e "$name" ]; then
    printf '%-8s entries=%s\n' "$name" "$(ls -A "$name" 2>/dev/null | wc -l)"
  else
    printf '%-8s MISSING\n' "$name"
  fi
done
