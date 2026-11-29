#!/bin/bash
#SBATCH --job-name=sft-N${N}-lr${LR_VAL}
#SBATCH --partition=a100_dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --gres=gpu:gpu:a100:2
#SBATCH --time=04:00:00
#SBATCH --output=logs/sft_N${N}_lr${LR_VAL}_%j.out
#SBATCH --error=logs/sft_%j.err

import os
os.environ["WANDB_API_KEY"] = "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"
os.environ["WANDB_BASE_URL"] = "https://forge.coreweave.com"

# Create logs directory if it doesn't exist
mkdir -p logs

# Load modules
module purge
module load cuda/12.6

# Navigate to project directory
cd /gpfs/scratch/sd6701/personal/salt/grpo/rose-rl

# Set HuggingFace cache to scratch (avoid filling home directory)
export HF_HOME=/gpfs/scratch/sd6701/.cache/huggingface

# Use environment variables with defaults so you can override at submit time
# Submit like: NUM_EXAMPLES=256 LR=1e-5 sbatch run_sft.sbatch
N=${NUM_EXAMPLES:-128}
LR_VAL=${LR:-1e-5}
BS=${BATCH_SIZE:-32}
STEPS=${N_STEPS:-200}

uv run python -m student.SFT_experiment \
    --max-examples $N \
    --lr $LR_VAL \
    --batch-size $BS \
    --gradient-accumulation-steps 4 \
    --n-sft-steps $STEPS \
    --eval-interval 50 \
    --output-dir checkpoints/sft_${N}
