#!/bin/bash
source ~/.bashrc
conda activate base

SUBMIT_DIR=/global/cfs/cdirs/m3269/difan/transition_state/RANGE-TS/model-training/nn_screening
PARAM_FILE=$SUBMIT_DIR/param_list.txt
TOTAL=$(wc -l < $PARAM_FILE)   # 540
NGPU=16

# Each rank processes jobs SLURM_PROCID, SLURM_PROCID+16, SLURM_PROCID+32, ...
for (( JOB_IDX = SLURM_PROCID; JOB_IDX < TOTAL; JOB_IDX += NGPU )); do
    LINE=$((JOB_IDX + 1))  # sed is 1-indexed
    PARAMS=($(sed -n "${LINE}p" $PARAM_FILE))

    FEAT=${PARAMS[0]}
    CA=${PARAMS[1]}
    CG=${PARAMS[2]}
    H=${PARAMS[3]}
    NL=${PARAMS[4]}

    echo "Rank $SLURM_PROCID | Job $JOB_IDX → feat=$FEAT ca=$CA cg=$CG h=$H nl=$NL on $(hostname)"

    python  $SUBMIT_DIR/screen_nn_settings.py \
        --feature       $FEAT \
        --cutoff_active $CA   \
        --cutoff_graph  $CG   \
        --hidden        $H    \
        --nlayer        $NL   \
        >> ${SUBMIT_DIR}/job${SLURM_PROCID}-add2.log 2>&1

done

echo "Rank $SLURM_PROCID finished all assigned jobs."

