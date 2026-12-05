# EXPERIMENTS

Log of every run: config, metrics, observations.

## M1: data facts (MVTec AD `screw`, CC BY-NC-SA 4.0, non-commercial use)
- Images 1024x1024, single-channel grayscale. Train: 320 good. Test: 41 good + 119 defective (160 total).
- Defect types: manipulated_front 24, scratch_head 24, scratch_neck 25, thread_side 23, thread_top 23.
- Defect area: median 0.25-0.52% of the image per type (min ~0.10%, max ~1.0%): ~1-10k pixels of ~1M.
- Screw pose is random (arbitrary rotation and position), unlike a fixed-fixture rig.
- Train mean intensity varies 170-200: mild lighting variation even within good images.
- Figure: results/m1_samples.png

---
## M2: baselines on MVTec `screw` (256x256, seed 0, fit on 300 good, 20 good held out for threshold, test 160)
Metric notes: per-type numbers = that type's defective images vs ALL 41 good test images. PRO integrated to FPR 0.3. Threshold = max score on the 20 held-out good val images (so it only reflects good-image variation).

### !! Data finding: lighting confound in MVTec `screw` (verified on raw 1024px files)
Median background grey level: train/good 198.9 (sd 5.8) | test/good 183.9 (sd 1.5) | test/defective 201.6 (sd 3.5).
Background brightness ALONE gives image AUROC = 1.000 on the test set. Mean intensity 1.000, image std 0.953, screw pixel count 0.855.
Good test images are ~15 grey levels darker than train and than the defective test images. Any method sensitive to global brightness is confounded.
Separately: a no-learning "darker pixel = anomalous" rule gets pixel AUROC 0.890 / PRO 0.651 because defects lie on the (dark) screw (99.3% of defect pixels fall in the dilated screw region, which is 26.5% of the image).

| run | config | image AUROC | pixel AUROC | PRO | test FPR@thr | recall@thr | fit s |
|---|---|---|---|---|---|---|---|
| ae_s256_seed0 | conv AE, 8x8x32 bottleneck, 60 ep, Adam 1e-3, bs16, MSE, map smoothed sigma=4, score=max | 0.811 | 0.974 | 0.892 | 0.049 | 0.109 | 276 |
| global_s256_seed0 | WRN50 ImageNet, GAP 2048-d, 1-NN L2 to 300 good | 0.697 | n/a (no map) | n/a | 0.0 | 0.067 | 10 |
| global_s256_seed0_norm (exploratory) | as above + per-image median-brightness normalisation to 200 | 0.755 | n/a | n/a | 0.0 | 0.050 | 10 |

Per type image AUROC: AE manip_front .733, scratch_head .809, scratch_neck .799, thread_side .789, thread_top .928 | Global manip_front .729, scratch_head .654, scratch_neck .664, thread_side .648, thread_top .794.
AE per type pixel AUROC .96-.99, PRO .85-.95 (see runs/ae_s256_seed0/metrics.json).

Observations
- AE pixel AUROC 0.974 is inflated: restricted to on-screw pixels it falls to 0.907 (a darkness rule gets 0.624 there). The heatmap (results/m2_ae_heatmaps.png) lights up the whole screw (threads, head, edges), not the defect. Reconstruction error tracks image complexity/texture, and the defects (0.1-1% of pixels) are not distinguishable from normal thread texture. High PRO here mostly reflects "screw vs paper".
- AE image AUROC (0.81) is likely partly the lighting confound, not defect detection. Not trusted until brightness is controlled.
- Global embedding: weak (0.70). Pooling 2048-d over the whole image averages away a 0.3%-area defect, and random screw pose adds large normal variation. Normalising brightness improves it to 0.755, consistent with the confound hurting it (good test images look "far" from train).
- Operating point: threshold = max over 20 val-good scores catches only 5-11% of defects (recall) with 0-5% false alarms: 20 val images is too few and the val max is dominated by train/test brightness shift. A val set with no defects cannot tell us where to put the threshold.
- Sanity: eval.py self-test: perfect maps -> 1/1/1; random -> .55/.50/.156 (theory for PRO ~0.15); big-found/small-missed -> pixel AUROC .996 vs PRO .500.
- Env note: faiss search segfaults on macOS multi-threaded with torch (OpenMP); pinned faiss to 1 thread. Needs SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())") for torchvision weight download.
