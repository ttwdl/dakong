#!/bin/bash
set -eu

# 本文件由 train_array.sbatch 调用。项目必须完整上传到一个全新的远端目录。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3_py310/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-decoder}"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "找不到 Conda 初始化脚本：$CONDA_SH" >&2
  exit 11
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
export PYTHONPATH="$PROJECT_ROOT/01_代码"
cd "$PROJECT_ROOT"
