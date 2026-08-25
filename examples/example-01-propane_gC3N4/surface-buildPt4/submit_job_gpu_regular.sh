#!/bin/bash
#SBATCH -J RANGE
#SBATCH -A m3269
#SBATCH --nodes 1
#SBATCH --constraint gpu
#SBATCH --qos regular
#SBATCH --time 47:30:00


ulimit -s unlimited
#export OMP_STACKSIZE=4G
#export OMP_NUM_THREADS=128
#export OMP_MAX_ACTIVE_LEVELS=1

date

srun -N $SLURM_NNODES -n 4 -c 32 --gpus-per-task=1 --gpu-bind=closest  wrapper.sh

date

