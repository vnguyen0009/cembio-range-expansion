#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=2:00:00
#SBATCH --job-name=gpu_run
#SBATCH --mem=32GB
#SBATCH --ntasks=2

echo 1 > /proc/sys/vm/overcommit_memory

OUTFILE="train_sector_seg.${SLURM_JOB_ID}.out"
ERRFILE="train_sector_seg.${SLURM_JOB_ID}.err"

# Redirect output and error streams
exec > "$OUTFILE" 2> "$ERRFILE"

source /home/nguyen.vy4/miniconda3/bin/activate
module load cuda/11.8

source /home/nguyen.vy4/miniconda3/etc/profile.d/conda.sh
export LD_LIBRARY_PATH=~/miniconda3/envs/tf213/lib:$LD_LIBRARY_PATH
conda activate tf213

echo "Training model..."
echo "Input data: ${1}"
echo "Model name: ${2}"
echo "Batch size: ${3}"

python3 src/run_train_predict_gpu.py --in_dir "$1" --model_name "$2" --batch_size $3

