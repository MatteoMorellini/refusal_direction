#!/bin/bash
#SBATCH --job-name=refusal_dir
#SBATCH --account=IscrC_CDPAD
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

# Usage (from the refusal_direction/ directory):
#   sbatch slurm/run_pipeline.sbatch google/gemma-7b-it
# The model must already be in $HF_HOME (download it on a login node first:
# compute nodes have no internet).

set -euo pipefail

MODEL_PATH=${1:?usage: sbatch slurm/run_pipeline.sbatch <hf_repo_id>}

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate

export HF_HOME=/leonardo_scratch/fast/IscrC_CDPAD/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# CE-loss eval data for step 5 (prepared on a login node with dataset/prepare_offline_loss_data.py)
export PILE_LOCAL_PATH=/leonardo_scratch/fast/IscrC_CDPAD/refusal_direction_data/pile_uncopyrighted_train_head.jsonl
export TOKENIZERS_PARALLELISM=false

echo "Job $SLURM_JOB_ID on $(hostname) | model: $MODEL_PATH"
nvidia-smi -L

python -m pipeline.run_pipeline --model_path "$MODEL_PATH"
