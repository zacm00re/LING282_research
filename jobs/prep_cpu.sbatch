#!/bin/bash
#SBATCH --job-name=prep
#SBATCH --partition=standard            # check `sinfo` for BlueHive's GPU partition name
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module load anaconda3 || true
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate carti
python -m carti_asr.data.segment && python -m carti_asr.data.split
