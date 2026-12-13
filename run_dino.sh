#!/bin/sh
# M5c: DINO ViT-S/16 backbone (blocks 5 and 8, 0-based, 3x3 local aggregation, 10% coreset). Config fixed in advance.
cd "$(dirname "$0")"; . .venv/bin/activate
export SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())") PYTHONUNBUFFERED=1
run() { name=$1; root=$2; shift; shift; [ -f results/runs/$name/metrics.json ] && { echo "skip $name"; return; }
        echo "=== $name $(date +%T)"; python src/run_patchcore.py --root $root --no_maps --name "$name" --backbone vit_small_patch16_224.dino --layers 5 8 "$@" 2>&1 | grep -E "image_auroc|pixel_auroc|\"pro\"|seconds_fit|ms_per|bank_mb|Error|Traceback|  [a-z_]+ +\{"; }
run abl_dino_448 data/mvtec_screw/screw --size 448
run abl_dino_256 data/mvtec_screw/screw --size 256
run mn_dino_448 data/mvtec_metal_nut/metal_nut --size 448
echo ALL_DONE
