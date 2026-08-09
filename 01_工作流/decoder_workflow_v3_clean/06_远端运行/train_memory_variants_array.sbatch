#!/bin/bash
#SBATCH --job-name=maunx_memory_variants
#SBATCH --account=zhaoxiaona
#SBATCH --partition=a100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-3%4
#SBATCH --time=2-00:00:00
#SBATCH --output=05_结果/slurm/%A_%a.out
#SBATCH --error=05_结果/slurm/%A_%a.err

set -eu

export PATH="/usr/local/bin:/usr/bin:/bin"
REMOTE_USER="${SLURM_JOB_USER:-$(id -un)}"
REMOTE_HOME="/home/$REMOTE_USER"
if [[ -z "$REMOTE_HOME" || ! -d "$REMOTE_HOME" ]]; then
  echo "无法确定远端 HOME。" >&2
  exit 10
fi
export HOME="$REMOTE_HOME"

PROJECT_ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd -P)"
mkdir -p "$PROJECT_ROOT/05_结果/slurm"
source "$PROJECT_ROOT/06_远端运行/activate_env.sh"

python "$PROJECT_ROOT/06_远端运行/remote_memory_variants_train.py"
