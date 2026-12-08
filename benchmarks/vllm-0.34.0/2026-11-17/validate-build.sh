#!/usr/bin/env bash
# CPU-only validation on openstack:/home/ubuntu/kike_dir; never submits Slurm.
set -euo pipefail
cd /home/ubuntu/kike_dir
image=vllm_openai_0.34.0-cu130-ray.sif
prefix=validation-vllm_openai_0.34.0-cu130-ray
test -f "$image"
sudo -n singularity test --cleanenv "$image" > "${prefix}-test.log" 2>&1
sudo -n singularity exec --cleanenv --bind "$PWD:/mnt/vec-inf-validation:ro" "$image" python3 /mnt/vec-inf-validation/validate-vllm034-build.py --ray-worker > "${prefix}-runtime.log" 2>&1
# pip check is diagnostic; inherited mismatches must be recorded, not hidden.
set +e
sudo -n singularity exec --cleanenv "$image" python3 -m pip check > "${prefix}-dependencies.log" 2>&1
check_status=$?
set -e
printf '%s\n' "$check_status" > "${prefix}-dependencies.exit-code"
sudo -n singularity exec --cleanenv --bind "$PWD:/mnt/vec-inf-validation:ro" "$image" python3 /mnt/vec-inf-validation/validate-vllm034-build.py --serve-help > "${prefix}-serve-help-all.log" 2>&1
sudo -n singularity exec --cleanenv --bind "$PWD:/mnt/vec-inf-validation:ro" "$image" python3 /mnt/vec-inf-validation/validate-vllm034-build.py --bench-help > "${prefix}-bench-help-all.log" 2>&1
sha256sum "$image" > "${image}.sha256"
stat -c '%s' "$image" > "${prefix}-image-bytes.txt"
printf '%s\n' CPU_IMAGE_VALIDATION_PASSED
