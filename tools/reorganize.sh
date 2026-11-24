#!/usr/bin/env bash
# tools/reorganize.sh
#
# 项目结构整理脚本（幂等，可重复执行）
# ==================================
#
# 整理后的结构：
#   Core/ UI/                       主程序源码
#   training/                       训练 / 验证 / 导出 / 数据集体检
#   tests/                          pytest 测试
#   tools/                          一次性工具脚本
#   packaging/                      PyInstaller + Inno Setup 打包
#   datasets/                       数据集「配置」(yaml)，数据本体在 ultralytics-8.3.163/datasets
#   ultralytics-8.3.163/            ultralytics 官方仓库（库源码保持官方原样 + 本地数据）
#
# 用法：
#   bash tools/reorganize.sh          # 实际执行
#   bash tools/reorganize.sh --dry    # 只打印将要执行的动作

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DRY=0
[ "${1:-}" = "--dry" ] && DRY=1

run() {
  if [ "$DRY" = "1" ]; then
    echo "[dry] $*"
  else
    echo "  -> $*"
    eval "$@"
  fi
}

move_if_exists() {
  local src="$1" dst="$2"
  [ -e "$src" ] || return 0
  if [ -e "$dst" ]; then
    echo "  [skip] 目标已存在，保留源: $src"
    return 0
  fi
  run mkdir -p "$(dirname "$dst")"
  run mv "$src" "$dst"
}

echo "=============================================="
echo " 项目整理  (root=$ROOT, dry=$DRY)"
echo "=============================================="

# ---------------------------------------------------------
echo
echo "[1/5] 清理可再生产物与缓存"
# ---------------------------------------------------------
run rm -rf build dist scratch .idea .pytest_cache
run rm -f ocr_debug.log
run rm -rf Core/ocr_debug_output
find . -type d -name '__pycache__' -not -path './.venv/*' -prune -exec rm -rf {} + 2>/dev/null || true

# ---------------------------------------------------------
echo
echo "[2/5] 目录骨架"
# ---------------------------------------------------------
run mkdir -p training tests tools packaging datasets docs/legacy

# ---------------------------------------------------------
echo
echo "[3/5] 脚本归位"
# ---------------------------------------------------------
for f in prepare_ocr_models.py shift_ais_time.py generate_tech_doc.py; do
  move_if_exists "scripts/$f" "tools/$f"
done
move_if_exists "scripts/build_installer.ps1" "packaging/build_installer.ps1"
for f in train.py train_ship_model.py validate.py export.py \
         test_performance.py verify_rapid_ocr.py; do
  run rm -f "scripts/$f"
done
run rmdir scripts 2>/dev/null || true

move_if_exists "ShipHeight.spec" "packaging/ShipHeight.spec"
move_if_exists "ShipHeight.iss"   "packaging/ShipHeight.iss"
move_if_exists "rthook_torch.py"  "packaging/rthook_torch.py"

# ---------------------------------------------------------
echo
echo "[4/5] 文档归档"
# ---------------------------------------------------------
move_if_exists "20260511暂未修改问题汇总" "docs/问题汇总"

# ---------------------------------------------------------
echo
echo "[5/5] 数据与训练输出归位到 ultralytics-8.3.163/"
# ---------------------------------------------------------
# 数据本体统一放 ultralytics-8.3.163/datasets/，训练输出放 ultralytics-8.3.163/runs/detect/
CLONE="ultralytics-8.3.163"
run mkdir -p "$CLONE/datasets" "$CLONE/runs/detect"

for name in MyShip MyOtherShipVedios ship; do
  move_if_exists "datasets/$name" "$CLONE/datasets/$name"
done
if [ -d "datasets/archives" ]; then
  for z in datasets/archives/*.zip; do
    [ -e "$z" ] || continue
    move_if_exists "$z" "$CLONE/datasets/$(basename "$z")"
  done
  run rmdir datasets/archives 2>/dev/null || true
fi
if [ -d "runs/detect" ]; then
  for d in runs/detect/*/; do
    [ -d "$d" ] || continue
    move_if_exists "$d" "$CLONE/runs/detect/$(basename "$d")"
  done
  run rm -rf runs 2>/dev/null || true
fi

echo
echo "=============================================="
echo " 整理完成。结构："
echo "   Core/ UI/            主程序源码"
echo "   training/            训练 / 验证 / 导出 / 数据集体检"
echo "   tests/               pytest 测试"
echo "   tools/               一次性工具脚本（含本脚本）"
echo "   packaging/           PyInstaller + Inno Setup 打包"
echo "   datasets/            数据集 yaml 配置"
echo "   ultralytics-8.3.163/ 官方 ultralytics 仓库 + 数据集 + 训练输出"
echo "=============================================="
echo
echo "提示：若要把 ultralytics 目录恢复成官方原样，运行"
echo "      bash tools/restore_official_ultralytics.sh"
