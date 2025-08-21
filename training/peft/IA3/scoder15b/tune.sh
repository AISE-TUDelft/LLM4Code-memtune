#!/bin/bash
#SBATCH --job-name=15b6g25b
#SBATCH --partition=gpu-a100
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=8000MB
##SBATCH --mem=80G
#SBATCH --gpus-per-task=4
#SBATCH --account=research-eemcs-st

# Deployment purposes
# This script is used to deploy run .py files on the cluster
cd /home/alialkaswan/scratch/LLM4Code-memtune/training/peft/IA3/scoder15b

# Load modules:
module load 2023r1 cuda/11.6
module load miniconda3

# Set conda env:
unset CONDA_SHLVL
source "$(conda info --base)/etc/profile.d/conda.sh"

export HF_HOME="/scratch/alialkaswan/.cache"

conda activate memenv
python3 train.py
conda deactivate
