#!/bin/bash
#SBATCH --job-name=flash1017-no-dspark-topology-ab
#SBATCH --partition=acc
#SBATCH --account=bsc70
#SBATCH --chdir=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work
#SBATCH --qos=acc_debug
#SBATCH --time=00:45:00
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --output=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261209T131159Z-flash1017-no-dspark-topology-ab-86b4b0/allocation-%j.out
#SBATCH --error=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261209T131159Z-flash1017-no-dspark-topology-ab-86b4b0/allocation-%j.err
#SBATCH --ntasks-per-node=1
set -eu
cd /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261209T131159Z-flash1017-no-dspark-topology-ab-86b4b0
status=0
for phase in tp4-pp2 tp8-pp1; do
    printf "Starting %s on %s\n" "$phase" "$SLURM_JOB_NODELIST"
    if bash "$phase/phase.sh" > "$phase/server-$SLURM_JOB_ID.out" 2> "$phase/server-$SLURM_JOB_ID.err"; then
        printf "Completed %s\n" "$phase"
    else
        status=1
        printf "Failed %s\n" "$phase" >&2
    fi
done
exit "$status"
