#!/bin/bash
#SBATCH -A cis260919-gpu
#SBATCH -p gpu
#SBATCH -J scene-baseline
#SBATCH --array=0-1%2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 01:15:00
#SBATCH -o /anvil/projects/x-cis260919/cdonthireddy/3dgs/logs/%x-%A_%a.out
#SBATCH -e /anvil/projects/x-cis260919/cdonthireddy/3dgs/logs/%x-%A_%a.err

set -euo pipefail

module --force purge
module load modtree/gpu
module load gcc/11.2.0
module load cuda/12.8.0
module load conda/2026.03

source /apps/anvil/external/apps/conda/2026.03/etc/profile.d/conda.sh
conda activate /anvil/projects/x-cis260919/cdonthireddy/envs/gaussian-splatting

export CC=gcc
export CXX=g++
export CUDAHOSTCXX=g++
export TORCH_CUDA_ARCH_LIST="8.0"
export LD_LIBRARY_PATH="/anvil/projects/x-cis260919/cdonthireddy/envs/gaussian-splatting/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

SCENES=("garden" "room")
SCENE="${SCENES[$SLURM_ARRAY_TASK_ID]}"

REPO=/anvil/projects/x-cis260919/cdonthireddy/3dgs/gaussian-splatting
DATA=/anvil/scratch/x-cdonthireddy/3dgs/datasets/mipnerf360/$SCENE
OUTPUT=/anvil/projects/x-cis260919/cdonthireddy/3dgs/outputs/$SCENE/baseline

test -d "$DATA/images"
test -f "$DATA/sparse/0/images.bin"
mkdir -p "$OUTPUT"
cd "$REPO"

echo "Baseline started: $(date)"
echo "Scene: $SCENE"
nvidia-smi

python -u train.py \
    -s "$DATA" \
    -m "$OUTPUT" \
    --eval \
    --disable_viewer \
    --data_device cpu \
    --iterations 30000 \
    --test_iterations 7000 15000 30000 \
    --save_iterations 7000 15000 30000 \
    --checkpoint_iterations 15000 30000

python -u render.py -m "$OUTPUT" --iteration 30000 --skip_train
python -u metrics.py -m "$OUTPUT"

echo "Baseline completed: $(date)"
du -sh "$OUTPUT"
