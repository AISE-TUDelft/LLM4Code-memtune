#!/bin/bash
#SBATCH --job-name=7btest
#SBATCH --partition=gpu-a100
#SBATCH --time=0:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8000MB
##SBATCH --mem=80G
#SBATCH --gpus-per-task=2
#SBATCH --account=research-eemcs-st

# Deployment purposes
# This script is used to deploy run .py files on the cluster
cd /home/alialkaswan/scratch/LLM4Code-memtune/training/peft/LoRA/scoder15b

# Load modules:
module load 2023r1 cuda/12.5 ## cuda/11.6
module load miniconda3

# Set conda env:
unset CONDA_SHLVL
source "$(conda info --base)/etc/profile.d/conda.sh"

export HF_HOME="/scratch/alialkaswan/.cache"

conda activate memenv
torchrun --nproc_per_node=4 train.py
conda deactivate
