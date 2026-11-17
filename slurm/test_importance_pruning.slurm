#!/bin/bash
#SBATCH -A cis260919-gpu
#SBATCH -p gpu
#SBATCH -J pruning-smoke
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /anvil/projects/x-cis260919/cdonthireddy/3dgs/logs/%x-%j.out
#SBATCH -e /anvil/projects/x-cis260919/cdonthireddy/3dgs/logs/%x-%j.err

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

REPO=/anvil/projects/x-cis260919/cdonthireddy/3dgs/gaussian-splatting
DATA=/anvil/scratch/x-cdonthireddy/3dgs/datasets/mipnerf360/bicycle
CHECKPOINT=/anvil/projects/x-cis260919/cdonthireddy/3dgs/outputs/bicycle/baseline/chkpnt15000.pth
OUTPUT=/anvil/projects/x-cis260919/cdonthireddy/3dgs/outputs/bicycle/pruning-smoke-75

cd "$REPO"

test -f "$CHECKPOINT"

if [[ -e "$OUTPUT" ]]; then
    echo "ERROR: Output already exists: $OUTPUT"
    exit 2
fi

mkdir -p "$OUTPUT"

echo "Smoke test started: $(date)"
nvidia-smi

python -u train.py \
    -s "$DATA" \
    -m "$OUTPUT" \
    --eval \
    --data_device cpu \
    --iterations 17000 \
    --test_iterations 17000 \
    --save_iterations 17000 \
    --checkpoint_iterations 17000 \
    --start_checkpoint "$CHECKPOINT" \
    --importance_log_interval 500 \
    --pruning_method importance \
    --target_retention 0.75 \
    --prune_from_iter 16000 \
    --prune_interval 4000 \
    --prune_events 3 \
    2>&1 | tee "$OUTPUT/training.log"

grep -q "Pruning: method=importance" "$OUTPUT/training.log"
grep -q "Training complete" "$OUTPUT/training.log"
test -f "$OUTPUT/point_cloud/iteration_17000/point_cloud.ply"
test -f "$OUTPUT/chkpnt17000.pth"

echo "PRUNING SMOKE TEST PASSED"
echo "Smoke test completed: $(date)"
du -sh "$OUTPUT"
