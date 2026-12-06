#!/bin/bash
#SBATCH -A cis260919-gpu
#SBATCH -p gpu
#SBATCH -J multiscene-pruning
#SBATCH --array=0-23%3
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH -t 01:00:00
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
METHODS=("random" "opacity" "opacity_volume" "importance")
RETENTIONS=("0.75" "0.50" "0.25")
LABELS=("75" "50" "25")

RETENTION_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
METHOD_INDEX=$(((SLURM_ARRAY_TASK_ID / 3) % 4))
SCENE_INDEX=$((SLURM_ARRAY_TASK_ID / 12))

SCENE="${SCENES[$SCENE_INDEX]}"
METHOD="${METHODS[$METHOD_INDEX]}"
TARGET_RETENTION="${RETENTIONS[$RETENTION_INDEX]}"
LABEL="${LABELS[$RETENTION_INDEX]}"

REPO=/anvil/projects/x-cis260919/cdonthireddy/3dgs/gaussian-splatting
DATA=/anvil/scratch/x-cdonthireddy/3dgs/datasets/mipnerf360/$SCENE
CHECKPOINT=/anvil/projects/x-cis260919/cdonthireddy/3dgs/outputs/$SCENE/baseline/chkpnt15000.pth
OUTPUT=/anvil/projects/x-cis260919/cdonthireddy/3dgs/outputs/$SCENE/${METHOD}-r${LABEL}

cd "$REPO"
test -f "$CHECKPOINT"

if [[ -e "$OUTPUT" ]]; then
    echo "ERROR: Output already exists: $OUTPUT"
    exit 2
fi
mkdir -p "$OUTPUT"

echo "Scene=$SCENE method=$METHOD retention=$TARGET_RETENTION"
nvidia-smi

python -u train.py \
    -s "$DATA" \
    -m "$OUTPUT" \
    --eval \
    --disable_viewer \
    --data_device cpu \
    --iterations 30000 \
    --test_iterations 30000 \
    --save_iterations 30000 \
    --checkpoint_iterations 30000 \
    --start_checkpoint "$CHECKPOINT" \
    --importance_log_interval 1000 \
    --pruning_method "$METHOD" \
    --target_retention "$TARGET_RETENTION" \
    --prune_from_iter 16000 \
    --prune_interval 4000 \
    --prune_events 3 \
    2>&1 | tee "$OUTPUT/training.log"

grep -q "Pruning: method=$METHOD" "$OUTPUT/training.log"
grep -q "Training complete" "$OUTPUT/training.log"
test -f "$OUTPUT/point_cloud/iteration_30000/point_cloud.ply"

python -u render.py -m "$OUTPUT" --iteration 30000 --skip_train
python -u metrics.py -m "$OUTPUT" 2>&1 | tee "$OUTPUT/metrics.log"

grep -q "SSIM" "$OUTPUT/metrics.log"
grep -q "PSNR" "$OUTPUT/metrics.log"
grep -q "LPIPS" "$OUTPUT/metrics.log"

echo "MULTISCENE RUN COMPLETED: $(date)"
du -sh "$OUTPUT"
