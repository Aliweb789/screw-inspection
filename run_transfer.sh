#!/bin/sh
# M5b: HELD-OUT transfer check on MVTec metal_nut. Configurations are FIXED here, chosen from the screw ablations,
# and are NOT re-tuned on metal_nut. Pre-registered in EXPERIMENTS.md before any metal_nut result existed.
cd "$(dirname "$0")"; . .venv/bin/activate
export SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())") PYTHONUNBUFFERED=1
ROOT=data/mvtec_metal_nut/metal_nut
run() { name=$1; shift; [ -f results/runs/$name/metrics.json ] && { echo "skip $name"; return; }
        echo "=== $name $(date +%T)"; python src/run_patchcore.py --root $ROOT --no_maps --name "$name" "$@" 2>&1 | grep -E "image_auroc|pixel_auroc|\"pro\"|seconds_fit|Error|Traceback|  [a-z_]+ +\{"; }
run mn_A_L23_256_seed0                                   # A: M3 default, unchanged
run mn_A_L23_256_seed1 --seed 1; run mn_A_L23_256_seed2 --seed 2   # noise floor on this dataset
run mn_B_L2_256     --layers 2                           # B: best layer choice from screw
run mn_C_L23_384    --size 384                           # C: best resolution from screw
run mn_D_L2_384     --layers 2 --size 384                # D: combination (exploratory: interaction never tested on screw)
echo ALL_DONE
