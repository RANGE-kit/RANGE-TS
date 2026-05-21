#!/bin/bash
source ~/.bashrc
conda activate base

SUBMIT_DIR=/pscratch/sd/z/zdf
DIRS=($(cat $SUBMIT_DIR/dir_list3.txt))
WORKDIR=${DIRS[$SLURM_PROCID]}

echo "Rank $SLURM_PROCID → $WORKDIR on $(hostname)"
cd $WORKDIR

python /pscratch/sd/z/zdf/driver_ts_search.py > ${WORKDIR}/rank.log 2>&1

