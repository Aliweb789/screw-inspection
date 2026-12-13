#!/bin/sh
# M5 ablations on MVTec screw, official (raw) protocol. One variable at a time vs the baseline:
# WRN50, layers 2+3, 256px, coreset 10%, seed 0  (= results/runs/patchcore_s256_L23_c0.1_seed0).
cd "$(dirname "$0")"; . .venv/bin/activate
export SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())") PYTHONUNBUFFERED=1
run() { name=$1; shift; [ -f results/runs/$name/metrics.json ] && { echo "skip $name"; return; }
        echo "=== $name $(date +%T)"; python src/run_patchcore.py --no_maps --name "$name" "$@" 2>&1 | grep -E "image_auroc|pixel_auroc|\"pro\"|seconds_fit|Error|Traceback" ; }
# noise floor
run abl_seed1 --seed 1; run abl_seed2 --seed 2
# layers
run abl_layers_2 --layers 2; run abl_layers_3 --layers 3; run abl_layers_34 --layers 3 4
# backbone
run abl_backbone_resnet18 --backbone resnet18
# coreset ratio
run abl_coreset_0.01 --coreset 0.01; run abl_coreset_1.0 --coreset 1.0
# few-shot (full bank so only the number of images changes)
for n in 1 5 10 25; do for s in 0 1 2; do run abl_fewshot_n${n}_s$s --n_train $n --subset_seed $s --coreset 1.0; done; done
run abl_fewshot_n50_s0 --n_train 50 --subset_seed 0 --coreset 1.0
run abl_fewshot_n100_s0 --n_train 100 --subset_seed 0 --coreset 1.0
# resolution / crop
run abl_res_128 --size 128; run abl_res_256_crop224 --size 256 --center_crop 224
run abl_res_384 --size 384
echo ALL_DONE
