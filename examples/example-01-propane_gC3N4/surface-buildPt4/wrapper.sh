#!/bin/bash
source ~/.bashrc
#conda activate base

SUBMIT_DIR=$SLURM_SUBMIT_DIR

# Each srun task gets a unique SLURM_PROCID (0,1,2,3)
JOB_DIR=${SUBMIT_DIR}/job-$((SLURM_PROCID + 1))

mkdir -p $JOB_DIR

#unset CUDA_VISIBLE_DEVICES

#export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
echo "Rank $SLURM_PROCID → $JOB_DIR on $(hostname)"

cd $JOB_DIR

pwd
python -c "import torch; print('Rank $SLURM_PROCID torch.cuda.is_available():', torch.cuda.is_available(), 'device_count:', torch.cuda.device_count())"

python ../input_RANGE.py > ${JOB_DIR}/rank${SLURM_PROCID}.log 2>&1


