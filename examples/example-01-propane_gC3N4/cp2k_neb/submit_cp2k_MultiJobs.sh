#!/bin/bash
#SBATCH -J CP2K
#SBATCH -A m3269
#SBATCH --image docker:cp2k/cp2k:2022.1
#SBATCH --nodes 3
#SBATCH --ntasks-per-node 128
#SBATCH --cpus-per-task 2
#SBATCH --constraint cpu
#SBATCH --qos regular
#SBATCH --time 47:50:00
#SBATCH -o log-%J.out
#SBATCH -e log-%J.err

export OMP_NUM_THREADS=2

bash wrapper.sh

