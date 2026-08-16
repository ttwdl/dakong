#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONDA_SH="$HOME/project/miniconda3_py310/etc/profile.d/conda.sh"
if [[ ! -f "$CONDA_SH" ]]; then
  echo "找不到远端 Conda 初始化脚本：$CONDA_SH" >&2
  exit 11
fi
source "$CONDA_SH"
conda activate decoder
export PYTHONPATH="$PROJECT_ROOT/01_代码"
export PYTHONUNBUFFERED=1
export V9_DATASET_CACHE="/project/zhaoxiaona/dadian/01_工作流/decoder_workflow/03_运行数据/icvl_121_float32_cache"
export V9_RESULT_ROOT="$PROJECT_ROOT/05_结果/remote_ablation"
export V9_EXECUTION_SITE="remote_ablation_a100"
cd "$PROJECT_ROOT"
