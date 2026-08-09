#!/bin/bash
set -eu

# 本文件由 train_array.sbatch 调用。项目必须完整上传到一个全新的远端目录。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-decoder}"

# 不同服务器安装位置可能不同；优先使用用户显式设置的路径，再检查常见位置。
if [[ -z "${CONDA_SH:-}" ]]; then
  for candidate in \
    "$HOME/project/miniconda3_py310/etc/profile.d/conda.sh" \
    "$HOME/miniconda3_py310/etc/profile.d/conda.sh"
  do
    if [[ -f "$candidate" ]]; then
      CONDA_SH="$candidate"
      break
    fi
  done
fi

if [[ -z "${CONDA_SH:-}" || ! -f "$CONDA_SH" ]]; then
  echo "找不到 Conda 初始化脚本；已检查 project/miniconda3_py310 和 miniconda3_py310。" >&2
  exit 11
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
export PYTHONPATH="$PROJECT_ROOT/01_代码"
cd "$PROJECT_ROOT"
