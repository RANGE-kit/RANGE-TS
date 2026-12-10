#!/bin/bash
source  ~/.bashrc
conda  activate  fairchem

SUBMIT_DIR=/pscratch/sd/z/zdf/bes-cat/task-02-with-nothing
DIRS=($(cat $SUBMIT_DIR/dir_list2.txt))
WORKDIR=${DIRS[$SLURM_PROCID]}

echo "Rank $SLURM_PROCID → $WORKDIR on $(hostname)"
cd $WORKDIR

python  input_RANGE.py  > ${WORKDIR}/output.log 2>&1
