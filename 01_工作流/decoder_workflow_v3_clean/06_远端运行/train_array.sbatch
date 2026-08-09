#!/bin/bash
#SBATCH --job-name=k16_v3_clean_split
#SBATCH --account=zhaoxiaona
#SBATCH --partition=a100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# 当前 exp002 只有 maun_x_full 的三个种子，不启动旧模型矩阵。
#SBATCH --array=0-2%3
#SBATCH --output=05_结果/slurm/%A_%a.out
#SBATCH --error=05_结果/slurm/%A_%a.err

set -eu

# 使用 ``sbatch --export=NIL`` 时不复制登录节点环境。这里从 Slurm 提供的用户名
# 恢复 HOME 和基础 PATH，避免部分计算节点禁止调用 getent。
export PATH="/usr/local/bin:/usr/bin:/bin"
REMOTE_USER="${SLURM_JOB_USER:-$(id -un)}"
REMOTE_HOME="/home/$REMOTE_USER"
if [[ -z "$REMOTE_HOME" || ! -d "$REMOTE_HOME" ]]; then
  echo "无法从系统账户信息确定远端 HOME。" >&2
  exit 10
fi
export HOME="$REMOTE_HOME"

PROJECT_ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd -P)"
mkdir -p "$PROJECT_ROOT/05_结果/slurm"
source "$PROJECT_ROOT/06_远端运行/activate_env.sh"

python "$PROJECT_ROOT/06_远端运行/remote_train.py"
