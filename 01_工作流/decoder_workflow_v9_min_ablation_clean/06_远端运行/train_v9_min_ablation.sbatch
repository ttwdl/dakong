#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=14-00:00:00
#SBATCH --job-name=v9_phiabl
#SBATCH --output=05_结果/slurm/%A_%a.out
#SBATCH --error=05_结果/slurm/%A_%a.err

set -euo pipefail
mkdir -p 04_检查报告 05_结果/slurm
source 06_远端运行/activate_env.sh
export V9_ABLATION_INDEX="$SLURM_ARRAY_TASK_ID"

echo "数组序号=$V9_ABLATION_INDEX；步骤1/2：结构与合同验收"
python 01_验收最小消融.py

echo "GPU预检按用户要求跳过；步骤2/2：从scratch开始固定200轮"
echo "仅允许续接本消融自己的last.pt"
python 03_训练指定消融.py
