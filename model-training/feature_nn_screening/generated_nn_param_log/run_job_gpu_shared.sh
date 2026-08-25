#!/bin/bash
#SBATCH -A m3269 
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 32
#SBATCH --gpus-per-task 1
#SBATCH --constraint gpu
#SBATCH --qos shared
#SBATCH --time 17:55:00
#SBATCH --output out.log
#SBATCH --error err.log
#SBATCH --job-name=Screen


ulimit -s unlimited
export OMP_STACKSIZE=4G
#export OMP_NUM_THREADS=128
export OMP_MAX_ACTIVE_LEVELS=1

date

python  $1  > job.log

date

