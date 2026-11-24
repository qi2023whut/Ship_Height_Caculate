#!/usr/bin/env bash
# tools/restore_official_ultralytics.sh
#
# 把 ultralytics-8.3.163 恢复成「官方 v8.3.163 发布内容 + 本地数据」
# ==================================================================
#
# 目标：
#   * ultralytics/ 库源码、仓库级文件（docs/ examples/ tests/ docker/ mkdocs.yml 等）
#     与官方 tag v8.3.163 完全一致
#   * 保留本地数据：datasets/（数据集）、runs/（训练输出）、yolo11n.pt 等权重
#   * 保留用户在库目录里改过的文件副本（备份到 datasets/legacy_yaml/）
#
# 用法：
#   bash tools/restore_official_ultralytics.sh          # 恢复（需要联网）
#   bash tools/restore_official_ultralytics.sh --check  # 只检查差异，不改动
#
# 依赖：curl（或 wget）、tar

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CLONE="ultralytics-8.3.163"
VERSION="v8.3.163"
TARBALL="/tmp/ultralytics-${VERSION}.tar.gz"
TMPDIR_="$(mktemp -d /tmp/ult-official-XXXXXX)"

CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

# 是否精简上游「用不到的数据集 yaml」(coco 等)。--keep-datasets 可关闭
PRUNE_DATASETS=1
[ "${1:-}" = "--keep-datasets" ] && PRUNE_DATASETS=0

echo "=============================================="
echo " 恢复官方 ultralytics $VERSION"
echo "=============================================="

# ---------------------------------------------------------------
# 1. 备份用户在库目录里改过/加过的文件
# ---------------------------------------------------------------
BACKUP="datasets/legacy_yaml"
mkdir -p "$BACKUP"
for f in mydata.yaml xz_mini.yaml vehicle.yaml boats.yaml; do
  src="$CLONE/ultralytics/cfg/datasets/$f"
  if [ -f "$src" ]; then
    cp -f "$src" "$BACKUP/$f"
    echo "已备份本地改动的配置: $BACKUP/$f"
  fi
done

# ---------------------------------------------------------------
# 2. 下载官方源码
# ---------------------------------------------------------------
if [ ! -f "$TARBALL" ]; then
  echo "下载官方源码包..."
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -o "$TARBALL" \
      "https://github.com/ultralytics/ultralytics/archive/refs/tags/${VERSION}.tar.gz"
  else
    wget -q -O "$TARBALL" \
      "https://github.com/ultralytics/ultralytics/archive/refs/tags/${VERSION}.tar.gz"
  fi
fi
echo "解压: $TARBALL"
tar -xzf "$TARBALL" -C "$TMPDIR_"
OFFICIAL="$TMPDIR_/ultralytics-${VERSION#v}"
[ -d "$OFFICIAL" ] || { echo "官方源码目录结构异常"; exit 1; }

# ---------------------------------------------------------------
# 3. 比对
# ---------------------------------------------------------------
echo
echo "---- 差异检查 (官方 -> 本地) ----"
diff -rq --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='.git' "$OFFICIAL" "$CLONE" 2>/dev/null | head -60 || true

if [ "$CHECK_ONLY" = "1" ]; then
  echo
  echo "(--check 模式，未做任何改动)"
  rm -rf "$TMPDIR_"
  exit 0
fi

# ---------------------------------------------------------------
# 4. 恢复：仓库级文件 + ultralytics 包（数据目录不动）
# ---------------------------------------------------------------
echo
echo "---- 恢复官方内容 ----"

# 4.0 先整体备份当前库目录，避免任何本地改动丢失
if [ -d "$CLONE/ultralytics" ]; then
  BACKUP_PKG="/tmp/ultralytics-local-backup-$(date +%Y%m%d-%H%M%S).tar.gz"
  tar -czf "$BACKUP_PKG" -C "$CLONE" ultralytics
  echo "  已备份当前库目录: $BACKUP_PKG"

  # 同时在仓库内留一份可长期保存的副本（docs/legacy/ultralytics_local_mods/）
  REPO_BACKUP="docs/legacy/ultralytics_local_mods"
  if [ ! -d "$REPO_BACKUP" ]; then
    mkdir -p "$REPO_BACKUP"
    cp -a "$CLONE/ultralytics/." "$REPO_BACKUP/"
    echo "  已备份到仓库: $REPO_BACKUP"
  fi
fi

# 4.1 仓库级文件（目录 / 文件 / 隐藏文件）
for item in docs examples tests docker .github \
            mkdocs.yml pyproject.toml CITATION.cff CONTRIBUTING.md \
            README.md README.zh-CN.md LICENSE .gitignore .dockerignore; do
  src="$OFFICIAL/$item"
  dst="$CLONE/$item"
  [ -e "$src" ] || continue
  rm -rf "$dst"
  cp -a "$src" "$dst"
  echo "  恢复 $item"
done

# 4.2 ultralytics 包本体（严格一致）
rm -rf "$CLONE/ultralytics"
cp -a "$OFFICIAL/ultralytics" "$CLONE/ultralytics"
echo "  恢复 ultralytics/ (官方包本体)"

# 4.2.1 精简：本项目用不到的上游数据集配置（coco 等）可删除
#      （官方内容保持一致的前提下，只删「用不到的数据集 yaml」，库代码零改动）
if [ "$PRUNE_DATASETS" = "1" ]; then
  KEEP="boats.yaml"
  for f in "$CLONE"/ultralytics/cfg/datasets/*.yaml; do
    [ -e "$f" ] || continue
    base="$(basename "$f")"
    case " $KEEP " in
      *" $base "*) continue ;;
    esac
    rm -f "$f"
    echo "    精简数据集配置: $base"
  done
fi

# 4.3 可编辑安装产生的 egg-info（官方仓库里没有，由 pip 生成）
if [ -d "$CLONE/ultralytics.egg-info" ]; then
  echo "  保留 ultralytics.egg-info (pip editable 安装生成)"
fi

echo
echo "---- 校验 ----"
diff -rq --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='.git' --exclude='datasets' --exclude='runs' \
  --exclude='ultralytics.egg-info' --exclude='*.pt' \
  "$OFFICIAL" "$CLONE" && echo "✅ 与官方 $VERSION 完全一致（数据目录除外）"

rm -rf "$TMPDIR_"
echo
echo "本地数据（datasets/、runs/、*.pt）均已保留。"