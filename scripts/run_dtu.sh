#!/bin/bash
# Full pipeline on one DTU scan: ACMMP depths -> carved init -> training -> mesh.
#   scripts/run_dtu.sh 24          (or sbatch it with a GPU)
# ACMMP_BIN points to the compiled ACMMP binary; DATA to the IDR-layout DTU scans.
set -euo pipefail
SCAN=scan${1:?usage: run_dtu.sh <scan id>}
DATA=${DATA:-data/dtu}
ACMMP_BIN=${ACMMP_BIN:-ACMMP/build/ACMMP}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ ! -f init/$SCAN/init_sdf.npy ]]; then
    if [[ ! -d work/$SCAN/ACMMP ]]; then
        python -m lip_tracer.acmmp --scene "$DATA/$SCAN" --work "work/$SCAN"
        "$ACMMP_BIN" "work/$SCAN"
    fi
    python -m lip_tracer.carve --scene "$DATA/$SCAN" --acmmp "work/$SCAN" --out "init/$SCAN"
fi
python -m lip_tracer.train --scene "$DATA/$SCAN" --init-grid "init/$SCAN/init_sdf.npy" --out "runs/$SCAN" "${@:2}"
