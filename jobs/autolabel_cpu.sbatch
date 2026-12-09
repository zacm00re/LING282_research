#!/bin/bash
#SBATCH --job-name=autolabel
#SBATCH --partition=standard            # check `sinfo` for BlueHive's GPU partition name
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module load anaconda3 || true
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate carti
python -u -m carti_asr.data.autolabel align --set autolabel.model=facebook/wav2vec2-base-960h
