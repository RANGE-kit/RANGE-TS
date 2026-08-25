#!/bin/bash
export OMP_NUM_THREADS=2

# Use PWD as base dir (works for both sbatch and salloc)
BASEDIR=${SLURM_SUBMIT_DIR:-$PWD}

# Auto-detect job directories
DIRS=($(ls -d $BASEDIR/nebopt-*/))
NODES=($(scontrol show hostnames $SLURM_NODELIST))
NJOBS=${#DIRS[@]}
NNODES=${#NODES[@]}

echo "Found $NJOBS jobs and $NNODES nodes"

if [ $NJOBS -ne $NNODES ]; then
    echo "ERROR: number of jobs ($NJOBS) does not match number of nodes ($NNODES). Exiting."
    exit 1
fi

#CP2K_INPUT=$BASEDIR/input-cp2k-neb
CP2K_INPUT=neb-1.restart

for i in $(seq 0 $((NJOBS-1))); do
    NODE=${NODES[$i]}
    WORKDIR=${DIRS[$i]}
    echo "Launching on $NODE in $WORKDIR"
    cd $WORKDIR
    source /global/cfs/cdirs/m3269/difan/transition_state/case-11-gC3N4/cp2k_neb/name_restart.sh  $CP2K_INPUT
    srun --nodes=1 --ntasks-per-node=128 --cpus-per-task=2   --nodelist=$NODE -D $WORKDIR   shifter --entrypoint cp2k -i $CP2K_INPUT -o $WORKDIR/job-nebopt.log &
    cd $BASEDIR
done

wait
echo "All jobs done"
