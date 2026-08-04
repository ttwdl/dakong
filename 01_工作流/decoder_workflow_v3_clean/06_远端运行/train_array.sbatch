#!/bin/bash
#SBATCH --job-name=k16_v3_clean_split
#SBATCH --account=zhaoxiaona
#SBATCH --partition=a100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-35%4
#SBATCH --output=05_结果/slurm/%A_%a.out
#SBATCH --error=05_结果/slurm/%A_%a.err

set -eu

PROJECT_ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd -P)"
mkdir -p "$PROJECT_ROOT/05_结果/slurm"
source "$PROJECT_ROOT/06_远端运行/activate_env.sh"

python "$PROJECT_ROOT/06_远端运行/remote_train.py"
