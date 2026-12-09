#!/bin/bash
#SBATCH --job-name=flash1017-c16-cache-ab
#SBATCH --partition=acc
#SBATCH --account=bsc70
#SBATCH --chdir=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work
#SBATCH --qos=acc_debug
#SBATCH --time=00:35:00
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --output=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261208T211055Z-c16-cache-ab/allocation-%j.out
#SBATCH --error=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261208T211055Z-c16-cache-ab/allocation-%j.err
#SBATCH --ntasks-per-node=1
#!/bin/bash
set -euo pipefail
cd '/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261208T211055Z-c16-cache-ab'
for phase in v034 v035; do
    echo "Starting $phase on $SLURM_JOB_NODELIST"
    bash "$phase/phase.sh" > "$phase/server-$SLURM_JOB_ID.out" 2> "$phase/server-$SLURM_JOB_ID.err"
done
