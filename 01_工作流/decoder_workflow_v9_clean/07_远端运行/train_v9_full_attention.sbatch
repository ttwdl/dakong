#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=14-00:00:00
#SBATCH --job-name=v9_fullattn
#SBATCH --output=05_结果/slurm/%j.out
#SBATCH --error=05_结果/slurm/%j.err

set -euo pipefail
mkdir -p 04_检查报告 05_结果/slurm
source 07_远端运行/activate_env.sh

echo "步骤1/2：结构与Loss C零基线合同验收"
python 01_验收V9结构与合同.py

echo "GPU预检按用户要求跳过；步骤2/2：从scratch开始200轮训练"
echo "只允许续接本次零基线Loss C任务自己的last.pt"
python 03_训练第十项.py
