#!/bin/bash
#SBATCH --partition=rome
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH -o /projects/prjs1025/data/hedge/tof_germany/build_tof_germany_dataset_%j.out

# Builds the German TOF crops and centre line labels with
# scripts/data/build_tof_germany_dataset.py. A CPU job, because a login node
# allows each user 4 CPUs and 8 GB (slowed above 4 GB), and the build was
# killed there after about a third of the 400 tiles. Set n_workers in the
# script cfg to --cpus-per-task.
# A rome core comes with 1.75 GB, so 32 cores give 56 GB, about 1 GB per
# worker with room to spare.
#
# Submit from anywhere: sbatch slurm/snellius_build_tof_germany_dataset.sh

cd "$HOME/dev/hedge-seg"
echo $(date)
echo $(git log -1 --pretty=%h) $(git branch --show-current)
git status --short

script_name=$HOME/dev/hedge-seg/scripts/data/build_tof_germany_dataset.py
echo "paths.py:"
cat $HOME/dev/hedge-seg/hedge_seg/paths.py
echo $script_name:
cat $script_name
echo "cpus per task: $SLURM_CPUS_PER_TASK"

source $HOME/.bashrc
conda activate hedge
echo "activate my virtual env: $CONDA_DEFAULT_ENV"

echo "start build"
PYTHONPATH=$HOME/dev/hedge-seg python -u $script_name
echo "end build"
echo $(date)
