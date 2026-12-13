# Screw inspection with PatchCore, written from scratch

A teaching/research project: build a visual anomaly detector that is trained on **good parts only**, then find out honestly where it works and where it breaks. PatchCore (frozen ImageNet backbone + memory bank of normal patches + nearest-neighbour distance) is implemented from scratch in PyTorch; `anomalib` is used only as a comparison baseline at the end.

Everything below is backed by a dated entry in [`EXPERIMENTS.md`](EXPERIMENTS.md) (hypotheses written *before* the runs, results, corrections). Every run saves its config, metrics and seed under `results/runs/<name>/`.

**Data.** MVTec AD `screw` (320 good train images, 160 test: 41 good + 119 defective, 5 defect types) as the main benchmark, and `metal_nut` (220 train, 22 good + 93 defective test) as a held-out check with frozen settings. No own photos were used (decision taken after the first photo batches showed pose, lighting and screw-type drift; see *What I learned*).

**Protocol.** Train on good images only. 20 of the train/good images are held out and used only to set a threshold. All reported numbers are on the test set. Metrics: image AUROC, pixel AUROC and PRO (per-region overlap, integrated to FPR 0.3), never accuracy alone. PRO is the more honest one here because the defects cover about 0.1-0.4 % of the image: a model that finds the big defects and misses the tiny ones still gets pixel AUROC 0.996 (self-test in `src/eval.py`).

## Headline results (MVTec `screw`, official raw images)

| Method | Image AUROC | Pixel AUROC | PRO | Fit | Inference |
|---|---|---|---|---|---|
| Autoencoder (conv, 8x8x32 bottleneck) | 0.811 | 0.974 | 0.892 | - | - |
| Global WRN50 embedding + kNN | 0.697 | n/a | n/a | - | - |
| anomalib PaDiM (ResNet18) | 0.805 | 0.980 | 0.904 | 16 s | 55 ms |
| **PatchCore (mine), WRN50 layers 2+3, 256 px, 10 % coreset** (3 seeds) | 0.946 +/- 0.003 | 0.991 | 0.947 | 145 s | 99 ms (batched) |
| anomalib PatchCore, same settings | 0.962 | 0.989 | 0.941 | 57 min | 249 ms |
| **PatchCore (mine), layer 2 only, 256 px ("fast")** | 0.971 | 0.994 | 0.961 | 139 s | 58 ms batched, 81 ms single image |
| PatchCore (mine), layer 2 only, 384 px ("best") | 0.977 | 0.9955 | 0.975 | 563 s | 250 ms |

Caveat that matters: the layer-2 settings were chosen by looking at test-set results, so they are optimistic by an unknown amount. `metal_nut` (not used for any choice) confirms the direction, but on PRO only.

Per defect type (image AUROC / PRO):

| Type | PatchCore L2+3 @256 | Fast: L2 @256 | Best: L2 @384 |
|---|---|---|---|
| manipulated_front | 0.915 / 0.973 | 0.976 / 0.988 | 0.977 / 0.974 |
| scratch_head | 0.930 / 0.976 | 0.989 / 0.994 | 0.997 / 0.998 |
| scratch_neck | 0.984 / 0.994 | 0.998 / 0.997 | 0.998 / 0.999 |
| thread_side | 0.901 / 0.915 | 0.895 / 0.924 | 0.919 / 0.959 |
| thread_top | 0.998 / 0.989 | 0.996 / 0.990 | 0.992 / 0.995 |

`thread_side` (a thin, low-contrast flaw on a repeating thread) is the hard one at every setting.

Transfer to `metal_nut` with frozen settings (image / pixel / PRO): L2+3 @256 0.999 / 0.990 / 0.940, L2 @384 1.000 / 0.988 / 0.961, DINO ViT-S @448 0.9995 / 0.9945 / 0.955. Image AUROC is saturated there, so PRO and pixel AUROC carry the information.

## Ablations (Milestone 5)

![ablations](results/m5_ablations.png)

Seed noise from 3 seeds: image +/-0.003, pixel +/-0.0004, PRO +/-0.006. Differences smaller than about 3x that are not claimed.

- **Layers.** Layer 2 alone (0.971) beats layers 2+3 (0.946); layer 3 alone is 0.892; adding layer 4 collapses to 0.702. Finer features beat more semantic ones for tiny defects.
- **Resolution.** 128 px 0.804, 256 px 0.946, 384 px 0.976. Defect size relative to the feature grid decides everything. Layer 2 and 384 px overlap rather than add up (together 0.977).
- **Backbone.** ResNet18 = WRN50 (0.948 vs 0.946) at a third of the bank size and 42 ms. DINO ViT-S/16 (blocks 5+8) is slightly worse on screw (0.935 at 448 px; 0.859 at 256 px, a 16x16 patch grid is too coarse) but as good as the best CNN on `metal_nut`. Feature resolution matters more than backbone family.
- **Coreset.** 1 % 0.949 / 10 % 0.946 / 100 % 0.955 (a 1258 MB bank and 832 ms). 10 % is a good trade; 1 % is nearly as good on image AUROC but loses PRO (0.925).
- **Few-shot.** Image AUROC with 1 / 5 / 10 / 25 / 50 / 100 good images: 0.49 / 0.51 / 0.57 / 0.71 / 0.78 / 0.87, versus 0.946 with 300. This reflects the random screw pose in MVTec screw (the bank has to cover all poses), not a general few-shot limit.

## Robustness and failure analysis (Milestone 6)

Fast config, only test images perturbed, threshold fixed from clean good images (1.191). Full table: `results/stress_test.csv`.

![stress](results/m6_stress.png)

- **A fixed threshold is the most fragile part.** Blur sigma 1 or noise sd 5, both barely visible, flag 100 % of good parts. Brightness x1.4 keeps image AUROC at 0.952 while PRO is 0.000 and every good part is flagged: AUROC alone would hide this.
- **Background swaps destroy it** (pixel AUROC 0.15-0.24, below chance: the map lights up the new background, not the screw). Camera shift tolerance is about 4 px at 256 px; rotation of 15 degrees or more fails.
- **Lighting confound.** In MVTec `screw`, background brightness alone separates train/good from test-defective with image AUROC 1.000 (defective images are brighter). The detector is not just a brightness detector (brightness-normalised run: 0.965 vs 0.971), but brightening images *raises* its image AUROC while PRO falls, so trust pixel AUROC and PRO more than image AUROC on this dataset.
- **Failure gallery** (`results/m6_failure_gallery.png`). At the default threshold 41 of 119 defects are missed (recall 0.655, 1 of 41 good flagged). In 34 of those 41 (83 %) the hottest point of the map *is* on the defect: the model localised it but the score fell below the threshold. The dominant failure is threshold calibration, not detection. False alarms come from unusual normal poses.
- **Cost-based threshold.** Assuming (not measured) a missed defect costs 20x a false alarm, a threshold chosen using test labels would catch 94 % of defects at 10 % false alarms, versus 66 % at 2 % for the max-of-20-good rule. My attempt to find such a threshold without labelled defects, using synthetic defects, failed: the synthetic defects were far too easy (AUROC 0.993 vs real 0.971). With 20 validation images the threshold is a guess; production would need more good images plus a few real defects.

![threshold](results/m6_threshold.png)

**Fix attempt for blur and noise (M9, `results/m9_robust.png`).** Refitting with each training image used three times (clean + blurred + noisy, same bank size) takes blur sigma 1-2 and noise sd 5-10 from "every good part rejected" to a 2-10 % false-alarm rate with image AUROC 0.88-0.95, at a clean cost of 0.012 image AUROC and no extra inference time. It does not extrapolate (blur sigma 3, noise sd 20-40 still fail), does nothing for camera shift or rotation, and per-image score normalisation alone only fixes the calibration, not the ranking.

**Fix attempt for background and shift (M10, `results/m10_crop.png`).** Segmenting the screw, painting the background a constant grey and centring the object fixes camera shift (8-16 px: false-alarm rate 0.37 / 1.00 -> 0.07 / 0.10) and incidentally small rotations and brightness changes, and repairs localisation under background swaps (pixel AUROC 0.2 -> 0.9). It does not fix the image-level decision under background swaps, fails on textured backgrounds, and costs 0.085 image AUROC on clean images (0.971 -> 0.886, localisation unchanged), which suggests part of the headline image AUROC came from the background-brightness cue.

**Threshold work (M11, `results/m11_threshold.png`).** With 10-fold out-of-fold scores of the 320 good training images, the old threshold (max of 20 held-out good images) turns out to be about the 99th percentile of good scores, estimated from a single-image statistic (sd 0.08; across a 5-95% range of that max, test results swing from 20% false alarms / 96% recall to 0% / 33%). Using the 95th percentile instead raises recall from 0.655 to 0.90 at 10% false alarms, which under an *assumed* 20:1 miss cost nearly halves the expected cost per part at 5% defect rate. The demo's default threshold is unchanged. Subtle synthetic defects failed again (too weak this time).

## Demo and latency (Milestone 7)

```bash
python src/stress_test.py   # fits the fast model once, saves results/models/screw_L2_256.pt (~2.5 min)
python src/demo.py          # Gradio at http://127.0.0.1:7860 (local only)
python src/latency.py       # per-stage latency report
```

The demo has a backend switch (CoreML by default if you ran `python src/export_coreml.py`, else PyTorch/MPS) and shows the anomaly map on a fixed colour scale, score vs a threshold slider, a "borderline" warning, a per-stage latency table, and a dropdown that applies the stress tests so you can watch the model fail. Batch-1 latency on this Mac: **81 ms on the GPU (MPS), 103 ms on CPU**. 55 % of it is nearest-neighbour search, not the CNN. A CoreML export (`python src/export_coreml.py`, one model containing backbone, memory bank, search and smoothing) runs in **27-37 ms** with the same accuracy in fp32; testing found an all-zero-output bug on CPU-only and a precision problem for fp16 on CPU (details in `EXPERIMENTS.md` M7b). An ONNX export (`python src/export_onnx.py`, dynamic batch size) is equally accurate but not faster on a Mac (152 ms with onnxruntime CPU, 79 ms with its CoreML provider); it is for portability, and was only tested on this machine. Batching gives the same scores but no speed-up per image here.

## anomalib comparison and a logical anomaly (Milestone 8)

anomalib PatchCore with identical settings lands within the band I set in advance (+0.016 image AUROC, -0.002 pixel, -0.006 PRO), so the from-scratch implementation reproduces the reference one; the remaining +0.016 is a small unexplained difference in its favour. The gap to the published ~98 % on `screw` (quoted from memory, not verified) is therefore not caused by my implementation. PaDiM is much worse at ranking images (0.805). anomalib's coreset step was about 10x slower than mine on the same machine (implementation, not algorithm).

The "two screws" logical-anomaly test is **inconclusive**: the pasted screws leave visible seams, a seam-only control scored higher than the images with an extra screw, so all it shows is that the detector flags paste artifacts. A real test needs a real logical-anomaly dataset (e.g. MVTec LOCO, not downloaded). By construction a patch-level nearest-neighbour method cannot count objects; this is an expectation, not a result shown here.

## What I learned

1. **Check the dataset before the model.** The first model result looked great; the lighting confound (brightness alone: AUROC 1.000) and a mistaken "file-number" finding I had to retract (an artifact of per-folder numbering) were found by sanity checks, not by the model. `src/sanity_check.py` encodes those checks (leakage, blur, exposure, framing, capture-order cues) and passes its own planted-defect self-test.
2. **Image AUROC alone misleads on tiny defects.** Pixel AUROC is nearly saturated everywhere; PRO and the per-type breakdown are where models differ.
3. **Resolution of the features beats model size.** Layer 2 at stride 8 beats deeper layers and bigger backbones; a ResNet18 matches a WRN50.
4. **Thresholds, not detectors, fail first.** Ranking quality survives many perturbations that wreck a fixed threshold. Calibration is the engineering problem.
5. **Tuning on the test set inflates results.** Ablation winners were picked on test data; the held-out `metal_nut` run is the guard, and it only partly agrees.
6. **Own data needs a protocol before photos.** My first photo batches had shifting pose, lighting, screw type and scale; I wrote a capture protocol (`docs/capture_protocol.md`) and then chose a second public dataset instead.
7. **Pre-registering hypotheses worked** (one pre-registered rule turned out degenerate when noise was ~0, and the log says so).

## What I'd do next

- Calibrate the threshold against your real cost ratio and defect rate. M11 found the old threshold is simply the 99th percentile of good scores estimated from 20 images (sd 0.08); an out-of-fold 95th percentile rule halves the expected cost under my assumed 20:1 miss cost, but the costs are assumptions and synthetic defects failed twice.
- Remaining robustness gaps: background swaps at the decision level (a learned segmenter or fixed rig; M10), and blur/noise beyond the augmented range (M9). Object-centred preprocessing fixes camera shift but costs clean image AUROC (M10).
- A real logical-anomaly test (MVTec LOCO) and a method that sees layout, not just patches.
- Own photos with the capture protocol, a locked rig and shuffled capture order, then re-run the sanity script before any model.
- Try a smaller coreset for speed, test the ONNX model on a CUDA or Linux machine, and add dynamic batching / quantisation.
- Investigate the unexplained +0.016 vs anomalib (k=9 re-weighting?) and the remaining gap to published numbers.

## Repository map

- `src/data.py`, `eval.py` (AUROC / pixel AUROC / PRO, with self-test), `features.py`, `patchcore.py`, `baselines.py`, `perturb.py`, `infer.py`, `demo.py`: core code. `run_*.py`, `stress_test.py`, `failure_gallery.py`, `threshold_analysis.py`, `latency.py`, `logical.py`, `anomalib_*.py`: experiments. `sanity_check.py`: dataset checker.
- `run_ablations.sh`, `run_transfer.sh`, `run_dino.sh`: the exact queues that produced the ablation tables.
- `results/`: plots, CSVs, per-run configs and metrics. `EXPERIMENTS.md`: the full lab notebook.
- Setup: Python 3.11, `pip install -r requirements.txt` (plus `certifi` for weight downloads on python.org Python). anomalib lives in a separate venv (`.venv-anomalib`, only needed for `src/anomalib_run.py`).

## Data attribution

Benchmark images (e.g. `results/m1_samples.png`, failure gallery) come from the MVTec AD dataset, Bergmann et al., CVPR 2019 / IJCV 2021, licensed CC BY-NC-SA 4.0 (non-commercial use only). The dataset itself is not redistributed here; download it from https://www.mvtec.com/company/research/datasets/mvtec-ad. Derived figures in this repository inherit the non-commercial, share-alike terms.
