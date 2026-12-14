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

---
## M3: PatchCore from scratch (src/features.py, src/patchcore.py, src/run_patchcore.py)
Config: WRN50 ImageNet (frozen), layers 2+3, 3x3 local aggregation, bilinear-upsample L3 to L2 grid (32x32 @256px), concat 1536 -> channel-avg-pool to 1024-d,
greedy coreset 10% (random-proj 128-d, seed 0) of 307,200 patches -> 30,720 x 1024 (126 MB), exact 1-NN (L2), bilinear upsample + Gaussian sigma 4, image score = max of map.
No centre crop (full 256x256 frame, so defects near the border are kept). Fit on 300 good, 20 good held out (val), test 160. Seed 0, single run.
Protocol decision (user): report BOTH. "official" = raw images (comparable to published); "norm" = per-image median-brightness normalisation to 200 (exploratory, label-free).

| run | image AUROC | pixel AUROC | PRO | test FPR@thr | recall@thr | fit s | ms/img infer |
|---|---|---|---|---|---|---|---|
| patchcore_s256_L23_c0.1_seed0 (official) | 0.946 | 0.991 | 0.948 | 0.024 | 0.748 | 145 | 99 |
| patchcore_s256_L23_c0.1_norm_seed0 (exploratory) | 0.943 | 0.991 | 0.947 | 0.024 | 0.689 | 149 | 100 |

Per type (official) image / pixel / PRO: manipulated_front .915/.993/.973 | scratch_head .930/.993/.976 | scratch_neck .984/.999/.994 | thread_side .901/.984/.915 | thread_top .998/.998/.989.
Recall at the val-max threshold: scratch_neck .92, thread_top 1.00, manipulated_front .62, scratch_head .62, thread_side .57.

Observations
- Local patch features fix what the baselines could not: image AUROC 0.81 (AE) / 0.70 (global) -> 0.946; pixel 0.991; PRO 0.948. The map points at defects, not at the whole screw (results/m3_patchcore_heatmaps.png).
- Confound check (lighting): official vs normalised protocols agree (0.946 vs 0.943); on-screw-only pixel AUROC 0.976 (AE: 0.907); within-class score-brightness correlation r=-0.05 (good), r=0.22 (defective). Median test-good score .799 vs val-good .773: only slightly higher. Evidence PatchCore is NOT exploiting the brightness gap, and that the gap costs it little. (Not proof; r=0.22 on defective images is mild.)
- Gap vs published: I recall the paper's screw category at roughly 98% image AUROC (verify against the paper's per-class table; I am quoting from memory). We are ~3-4 points lower. Candidate causes, UNTESTED until M5: (a) 256px full frame vs paper's 256->224 centre-crop pipeline details, (b) 300 of 320 train images (20 held out), (c) single seed / coreset randomness, (d) no 512-px or ensemble variants, (e) the lighting shift on test/good.
- Weakest type: thread_side (img .901, PRO .915): thin fragmentary defect (~0.26% area, 3 specks); in the median example the hottest region is far from the defect. Easiest: thread_top, scratch_neck.
- Operating point: threshold = max over 20 val-good scores -> 2.4% false alarms, 75% recall. Good-only validation still gives an arbitrary threshold; M6 will use a cost argument.
- Cost: bank 126 MB, fit 145 s (coreset ~140 s of it), inference ~99 ms/img on MPS (torch exact search). FAISS exact search agrees with torch search to 2.5e-6 (src/faiss_check.py, run in a torch-free process).
- Engineering notes: (1) greedy coreset naive form (P-P[j]) cost 45 ms/iter (~23 min); |a|^2+|b|^2-2a.b mat-vec form 4.8 ms/iter (2.5 min); (2) first attempt stalled from memory pressure on 16 GB (duplicate feature copies), fixed by preallocation and batched scoring; (3) faiss and torch cannot safely share a process on this Mac (libomp), so FAISS is used only for the isolated equivalence check; (4) MPS lacks non-divisible adaptive_avg_pool1d, replaced by an equivalent pooling-matrix matmul (verified allclose).

---
## M4a: dataset sanity-check tool (src/sanity_check.py)
- Self-test (`--selftest`): synthetic photos with planted faults. Caught: blur, overexposure, misframing, identical-bytes leak, same-filename leak, quality-90 re-saved near-duplicate, planted darker defect class (bg AUROC 1.00). No false flags on clean images.
- Findings while building it: (1) the first near-duplicate test (16x16 average hash) flagged nearly every pair, because fixed-rig photos all look alike; replaced by comparison against the typical distance between genuinely different train shots. (2) Screw area/position can be the defect itself (bent), so those cues are INFO, while background brightness and sharpness can never be a real defect signal and are WARN. (3) Limit: heavily re-compressed copies (q~50) or a second shot of the same placement are not distinguishable from a new shot on a fixed rig by pixels alone.
- Run on MVTec `screw` (same layout): independently reproduces the M2 lighting finding (bg AUROC 1.00 train/good vs test/good and test/good vs every defect type) and adds a new one: file number alone separates train/good from test/good with AUROC 0.94. MVTec's numeric filenames repeat across folders, so the filename-overlap check is noise there (not a leak). 133 images flagged MISFRAMED because MVTec's pose is random, which is expected and irrelevant to a fixed rig.

---
## M5: ablations on MVTec `screw` (official raw protocol; one variable vs baseline WRN50 L2+3, 256px, coreset 10%, seed 0)
Driver: run_ablations.sh; summary: src/summarize_ablations.py -> results/ablations.csv, results/m5_ablations.png. All runs: fit 300 good, test 160, seed 0 unless noted.
**Noise floor** (3 seeds: seed changes val split, fit set and coreset init): image AUROC 0.9454 +- 0.0032 sd (0.942-0.948), pixel 0.9911 +- 0.0004, PRO 0.9465 +- 0.0056. Differences below ~0.01 image AUROC / ~0.015 PRO are not distinguishable from noise.

| variable | setting | image | pixel | PRO | bank MB | fit s | ms/img |
|---|---|---|---|---|---|---|---|
| baseline | WRN50 L2+3, 256, 10% | 0.946 | 0.991 | 0.948 | 126 | 145 | 99 |
| layers | L2 only | **0.971** | 0.994 | 0.961 | 63 | 139 | 58 |
| layers | L3 only | 0.892 | 0.968 | 0.835 | 32 | 25 | 28 |
| layers | L3+4 | 0.702 | 0.878 | 0.617 | 32 | 26 | 39 |
| backbone | ResNet18 (L2+3, 384-d) | 0.948 | 0.993 | 0.959 | 47 | 134 | 42 |
| coreset | 1% | 0.949 | 0.985 | 0.925 | 13 | 23 | 36 |
| coreset | 100% (no subsampling) | 0.955 | 0.991 | 0.942 | 1258 | 10* | 832 |
| resolution | 128 | 0.804 | 0.924 | 0.690 | 32 | 19 | 14 |
| resolution | 256 -> centre crop 224 | 0.958 | 0.989 | 0.936 | 96 | 94 | 66 |
| resolution | 384 | **0.976** | **0.995** | **0.972** | 283 | 581 | 432 |
(*100%: no coreset step.)

Few-shot (full bank, so only the number of images changes; image AUROC, mean over 3 random subsets for n<=25, 1 subset for 50/100): n=1 0.49 | 5 0.51 | 10 0.57 | 25 0.71 | 50 0.78 | 100 0.87 | 300 (10% coreset) 0.946. Still rising at 300.

Conclusions (what the data says)
1. Layers: layer 2 alone beats layers 2+3 by 0.025 image AUROC (~8 sd), L3-only is worse (0.892) and L3+4 collapses (0.70). Fine, low-level features matter for 0.3%-area defects; deeper/coarser layers lose them. Hypothesis (UNTESTED): adding layer 3 adds pose/rotation-sensitive variation to normal patches (MVTec screw has random pose), raising normal-patch distances.
2. Backbone: ResNet18 matches WRN50 within noise (0.948 vs 0.946; PRO 0.959 vs 0.948) at 2.7x smaller bank and 2.3x faster inference. The big backbone is not needed here. ViT/DINO NOT yet run.
3. Coreset: image AUROC is flat within noise from 1% to 100% (0.949/0.946/0.955), but 1% hurts localisation (pixel .985, PRO .925 vs .991/.948). 1% = 100x less memory and ~3x faster inference than 100% (13 MB/36 ms vs 1.26 GB/832 ms). Detection survives aggressive subsampling; precise localisation needs a denser bank.
4. Resolution: 128 px destroys small defects (0.80). 384 px is best (0.976/0.995/0.972) but costs 4x fit time (581 s), 2.2x memory, 4.4x inference (432 ms). Centre-crop 224 gives +0.012 image AUROC (marginal vs noise) but lower pixel/PRO (border defects cut).
5. Few-shot: near chance (0.49-0.57) for <=10 images and still climbing at 300. On MVTec screw this reflects RANDOM POSE: every rotation/position of normal screws must be covered by the bank. NOT transferable to a fixed rig, where we expect far fewer images to suffice. Must be re-measured on own/other fixed-pose data.

Caveats (important)
- SELECTION ON TEST: these comparisons rank configurations by TEST-set AUROC, i.e. hyper-parameter selection on the test set. The best numbers (L2: 0.971, 384: 0.976) are optimistic. MVTec has no defective validation images. Plan: use the second dataset as a held-out check: pick settings from screw ablations, evaluate on the second dataset WITHOUT re-tuning.
- Interactions untested (e.g. L2 at 384 px). Effects measured one at a time are not guaranteed additive.
- Lighting confound (M2) still present in the test set; all conclusions are on that benchmark.
- Own-data ablations skipped (decision: no own photos; second public dataset instead).

---
## M5b: PRE-REGISTERED held-out transfer check on MVTec `metal_nut` (written BEFORE any metal_nut run)
Why: the screw ablations ranked settings by test AUROC (selection on the test set, so optimistic). metal_nut is a different object, never used to choose anything; settings are frozen below and NOT re-tuned.
Dataset facts expected (from MVTec docs, verify on extraction): defect types bent, color, flip, scratch; random in-plane rotation; flip = nut upside down (closest thing to a logical anomaly: also useful for M8).
Runs (run_transfer.sh), official raw protocol, 256px unless stated, coreset 10%, WRN50, seed 0, same split rules (20 held-out train/good for the threshold):
- A: layers 2+3, 256 (M3 default). Also seeds 1,2 -> noise floor ON THIS DATASET.
- B: layers 2, 256.   C: layers 2+3, 384.   D: layers 2, 384 (combination, exploratory).
Hypotheses (decided in advance): H1 B >= A (layer-2-only transfers). H2 C > A (higher resolution transfers). H3 D >= max(B, C) (effects add). A difference counts only if larger than ~3x the noise sd measured on metal_nut.
Report as measured, including if they fail to transfer. If H1/H2 fail, the screw conclusions are dataset-specific, and that is the finding.
Also: run src/sanity_check.py on metal_nut first (lighting/file-order confounds, as found on screw) and report before interpreting results.

---
## CORRECTION (found while sanity-checking metal_nut, 2026-12-13)
- The M4a entry said the sanity tool found "file number alone separates train/good from test/good with AUROC 0.94" on MVTec screw, and I interpreted it as a different numbering/shooting order. THAT WAS WRONG. MVTec numbers files from 000 within each folder; train/good has 320 files (0-319) and test/good has 41 (0-40), so test numbers are lower by construction. The cue is an artifact of folder sizes, not of capture order. The same artifact appears on metal_nut (0.95). It would also fire falsely on our own naming scheme because numbering restarts per (split,type).
- Fix (src/sanity_check.py): removed the file-number cue; capture order is now checked only from real time information: EXIF DateTimeOriginal, or an optional `shot_order` column in log.csv. Tested with a planted "defects shot last" CSV (warns, AUROC 1.00) vs shuffled (no warning).
- Unchanged and still valid: the screw lighting confound (background brightness AUROC 1.00, verified on raw 1024px files).
- Also fixed: the screw-region detector assumed dark object on a light background (all metal_nut images were flagged, 0% area). It now uses |pixel - background| > 30, so light-on-dark and shiny-on-paper both work. On metal_nut (black background) the UNDEREXPOSED flag fires on every image by design (background ~27) and is not meaningful there.

## M5b: metal_nut data checks (before any model result)
- Archive passed xz -t; extracted to data/mvtec_metal_nut/metal_nut. Train/good 220; test: good 22, bent 25, color 22, flip 23, scratch 23 (93 defective). Images 700x700 RGB. Counts match the published split.
- Lighting: background grey train/good 25.3 vs test/good 27.1 (AUROC 0.91): a consistent but tiny gap (~1.8 of 255 levels, vs 15 levels on screw). test/good vs test/bent 27.1 vs 29.4 (AUROC 0.85); flip 27.7 (0.86). Small, but present: flag it when interpreting results.
- 'sharp' separates flip from good (AUROC 1.00; 18.2 vs 53.2): expected, a flipped nut shows its smooth underside, so this is the defect itself and not a capture artifact (the metric is image-content dependent). Likewise centroid x for flip (INFO).

## M5b RESULTS: pre-registered transfer check on metal_nut (settings frozen from screw; official raw protocol; fit 220 good (200 after 20 val held out... see config), test 115)
| run | image AUROC | pixel AUROC | PRO | bank MB | fit s | ms/img | val-max threshold: FPR / recall |
|---|---|---|---|---|---|---|---|
| A  L2+3, 256 (seed 0 / 1 / 2) | 0.999 / 0.999 / 0.999 | 0.9897 / 0.9896 / 0.9896 | 0.9396 / 0.9390 / 0.9394 | 84 | 77 | 76 | 0.045 / 1.00 |
| B  L2, 256 | 0.9985 | 0.9898 | 0.9564 | 42 | 73 | 45 | 0.182 / 1.00 |
| C  L2+3, 384 | 1.000 | 0.9902 | 0.9552 | 189 | 281 | 288 | 0.091 / 1.00 |
| D  L2, 384 | 1.000 | 0.9882 | 0.9615 | 94 | 274 | 184 | 0.000 / 0.968 |
Per type (img/pix/PRO), A: bent .998/.997/.982, color 1.000/.995/.986, flip 1.000/.988/.959, scratch .998/.981/.939. D: bent 1.000/.996/.985, color 1.000/.996/.990, flip 1.000/.989/.964, scratch 1.000/.987/.947.
Noise floor on this dataset is tiny (3 seeds of A: image 0.999 sd ~0, pixel sd 0.0001, PRO sd 0.0003) because performance is saturated.

Readout against the pre-registered hypotheses
- IMAGE AUROC IS AT THE CEILING (0.999-1.000): it cannot discriminate between settings. A 0.0005 difference (B vs A) equals ONE misordered good/defect pair out of 22x93 = 2046; not meaningful. My pre-registered rule "difference > 3x noise sd" is degenerate when sd ~ 0 (any single pair would pass), a flaw in how I stated the rule, so for image AUROC the hypotheses are untestable here, not "failed".
- PRO has headroom and a measurable noise floor: H1 (L2 >= L2+3): B 0.956 vs A 0.939 (+0.017, ~50x the seed sd) SUPPORTED for localisation. H2 (384 > 256): C 0.955 vs A 0.939 (+0.016) SUPPORTED for localisation. H3 (D >= max(B,C)): D 0.9615 vs 0.9564 / 0.9552 (+0.005): SUPPORTED, effects roughly (not fully) additive: the two gains of ~+0.016 combine to +0.022. Pixel AUROC differences are <= 0.0014 (D slightly lowest at 0.9882: tiny).
- Net: the screw conclusions (shallow layer, higher resolution) TRANSFER to a second object, but only the localisation metric (PRO) can show it. Detection is saturated on metal_nut. Do not read this as proof the same gains hold for image-level detection on harder objects: that evidence comes from screw alone.
- Weakest defect type: scratch (PRO 0.94-0.95); strongest: color. flip (nut upside down) is detected perfectly (1.000) because the underside LOOKS different: it is a visible-appearance anomaly, not a logical one, so it is not the logical-anomaly test for M8.
- Thresholding: the same rule (max of 20 held-out good scores) gives wildly different operating points on near-identical rankings: FPR 0.045 (A) / 0.182 (B) / 0.091 (C) / 0.000 with recall 0.968 (D). Perfect ranking does not give a usable threshold; 20 good validation images are too few. Carry into M6.
- "Too good to be true" checks: no identical-bytes or near-duplicate leakage between train and test (the only sanity "errors" are MVTec's repeated 000.png file names); the background-brightness gap is only ~1.8 of 255 levels (AUROC 0.91), far smaller than screw's 15; 0.999-1.000 on metal_nut is in line with what published PatchCore reports for this category (from memory: ~99.9-100%). Residual risk: the small brightness gap may add a little; not ablated (per-image median normalisation is unsuitable for a black background).
- Open items in M5: DINO/ViT backbone (needs weight download); L2@384 on screw (D was only run on metal_nut); own-data ablations skipped (decision: no own photos).

---
## M5c: PRE-REGISTERED DINO ViT backbone (written before any DINO result)
Backbone: timm vit_small_patch16_224.dino (DINO ViT-S/16, self-supervised, Apache-2.0, 86.7 MB). Features: blocks 5 and 8 (0-based, 6th and 9th of 12), concatenated -> 768-d, 3x3 avg-pool, dynamic positional-embedding interpolation, coreset 10%, seed 0. ONE config, chosen a priori (mid blocks, by analogy with CNN layers 2+3); not tuned.
Runs: screw @448 (28x28 grid, comparable patch count to CNN @256), screw @256 (16x16 grid, coarse), metal_nut @448 (held-out check).
Hypotheses: H4 DINO@448 on screw lands within the CNN range (image AUROC ~0.94-0.98); H5 DINO@256 is clearly worse than @448 because a 16-px patch grid on a 256 image is too coarse for 0.3%-area defects (same trend as CNN resolution ablation).
Comparison caveat: ViT and CNN differ in input resolution requirement and patch stride (16 vs 8), so "backbone" here also changes the effective feature resolution.

## M5c RESULTS: DINO ViT-S/16 and the layer-2 x 384px combination (official raw protocol)
| dataset | run | image | pixel | PRO | bank MB | fit s | ms/img | val-max thr FPR / recall |
|---|---|---|---|---|---|---|---|---|
| screw | L2, 384 (combination) | **0.977** | **0.9955** | **0.975** | 142 | 563 | 250 | 0.024 / 0.739 |
| screw | DINO ViT-S blocks 5+8, 448 | 0.935 | 0.988 | 0.931 | 72 | 99 | 76 | 0.049 / 0.513 |
| screw | DINO ViT-S blocks 5+8, 256 | 0.859 | 0.931 | 0.748 | 24 | 21 | 17 | 0.024 / 0.328 |
| metal_nut | DINO ViT-S blocks 5+8, 448 | 0.9995 | 0.9945 | 0.955 | 48 | 55 | 66 | 0.045 / 0.989 |
Screw summary (image/pixel/PRO): baseline L2+3@256 .946/.991/.948 | L2@256 .971/.994/.961 | L2+3@384 .976/.995/.972 | L2@384 .977/.9955/.975 | ResNet18 .948/.993/.959 | DINO@448 .935/.988/.931. Figure: results/m5_ablations.png.

Readout
- Combination on screw: L2@384 (0.977) is NOT better than either single change on image AUROC (L2@256 0.971, L2+3@384 0.976; noise sd ~0.003), and gains only +0.003 PRO over L2+3@384 (0.972). The two improvements overlap: both give the model finer spatial detail for 0.3%-area defects (layer 2 = stride-8 features, 384 = more pixels per defect), so they target the same bottleneck instead of stacking. (Hypothesis; consistent with metal_nut where the PRO gains were only partly additive: +0.017, +0.016 -> +0.022.) Cost of the extra 384 px: 563 s fit, 250 ms/img vs 139 s / 58 ms for L2@256.
- DINO: H4 (within 0.94-0.98 on screw) narrowly NOT supported, DINO@448 = 0.935, a bit below the WRN50 L2+3@256 baseline (0.946, ~3 sd) and well below the layer-2 settings (0.971-0.977). H5 supported: @256 (16x16 patch grid, each patch = 16px) collapses to 0.859 (PRO 0.748), the same resolution trend as the CNNs. On metal_nut DINO@448 is as good as the best CNN setting on detection (0.9995) and best on pixel AUROC (0.9945, vs 0.988-0.990) with PRO 0.955 (B 0.956, C 0.955, D 0.962). Self-supervised ViT features are competitive on a easy object, not on the harder screw; with stride 16 it has coarser features than a stride-8 CNN layer.
- Backbone conclusion: for these defects, feature RESOLUTION matters more than backbone family or size: ResNet18 = WRN50, a stride-16 ViT is a bit worse and falls apart at low input resolution. The cheap high-resolution CNN (layer 2) is the best single-change setting.
- Selection caveat stands: L2@384 (0.977) and L2@256 (0.971) are best on the screw TEST set, i.e. chosen on test. Optimistic by an unknown amount; metal_nut (not used for selection) supports the direction on PRO only.

## M5 STATUS: complete for MVTec (screw + metal_nut). Not done: own-data ablations (own photos skipped by decision).
Candidate operating configs for the remaining milestones: FAST = WRN50 layer 2, 256px, 10% coreset (0.971/0.994/0.961; 63 MB, 139 s fit, 58 ms/img); BEST = WRN50 layer 2, 384px (0.977/0.9955/0.975; 142 MB, 563 s fit, 250 ms/img).

---
## M6: Robustness and failure analysis (fast config: WRN50 layer 2, 256 px, 10% coreset, seed 0; screw)
Setup: model fitted once on 300 clean train/good images (saved to results/models/, git-ignored). ONLY the test images are perturbed (never training). Threshold = max score over the 20 held-out clean good images (1.191). Perturbation examples: results/m6_perturbation_examples.png. Full table: results/stress_test.csv; plots: results/m6_stress.png. Scripts: src/perturb.py, stress_test.py, stress_followup.py, failure_gallery.py, threshold_analysis.py.
Clean: image 0.971, pixel 0.994, PRO 0.961; at threshold FPR 0.024, recall 0.655.

### Stress results (image AUROC / PRO / false-alarm rate on good parts at the clean threshold)
| perturbation | mild | moderate | strong |
|---|---|---|---|
| brightness gain | x0.8: .955/.949/0.02 | x1.2: .992/.769/0.00 | x1.4: .952/**0.000**/**1.00** |
| lamp gradient | 0.1: .967/.951/0.02 | 0.2: .970/.901/0.05 | 0.4: 1.000/.350/1.00 |
| blur sigma | 0.5: .960/.960/0.02 | 1: .648/.914/**1.00** | 3: .422/.837/1.00 |
| noise sd | 5: .928/.937/**1.00** | 10: .669/.873/1.00 | 40: .377/.699/1.00 |
| camera shift | 2px: .960/.964/0.02 | 4px: .936/.959/0.02 | 8px: .795/.926/0.37; 16px: .656/.697/1.00 |
| rotation | 5deg: .949/.956/0.00 | 15deg: .598/.824/1.00 | 45deg: .479; 90deg: .709/.917/0.80 |
| background swap | dark .673 / bright .432 / texture .500 / gradient .488, PRO ~0.000 in all |

### Findings (what the numbers do and do not show)
1. Fixed threshold is the most fragile part. Sigma-1 blur (barely visible) or sd-5 noise (barely visible) puts the false-alarm rate at 100%: every good part rejected. Image AUROC for those drops less than the FAR suggests in some cases, i.e. the RANKING partly survives while the CALIBRATION does not. Brightness x1.4 is the extreme: image AUROC 0.952 looks fine while PRO is 0.000 and every good part is flagged. Reporting AUROC alone would hide this.
2. Anomaly = "differs from what the bank has seen". Any systematic change (sharpness, noise, lighting, background) makes whole-image patches unfamiliar; PatchCore has no notion of "irrelevant" change. Background swap kills it (pixel AUROC ~0.15-0.24, BELOW 0.5: the map lights up the new background, not the screw).
3. Rotation is sensitive but partly an artifact: lossless np.rot90 (no interpolation) still drops image AUROC to 0.67-0.81 (pixel/PRO stay high, .98/.92), so orientation itself matters. The training set has random poses (M5 few-shot), but with 300 images the bank does not cover all orientations well. A half-pixel resample control (interpolation blur only) gives 0.899 / FPR 0.37, so part of the rotation damage in the interpolating test is the same interpolation-blur effect as finding 1.
4. WARNING, confound interaction: for brightness x1.2 and lamp gradient 0.3-0.4, image AUROC RISES to 0.99-1.00 while PRO falls (0.77, 0.61, 0.35). Reason: defective screw photos have brighter backgrounds (202 vs 184 grey) in MVTec screw (M2 finding; background brightness alone = AUROC 1.000). Brightening everything amplifies the existing gap and the Spearman(score, background) among defective images rises from +0.24 to +0.69. The 0.97 baseline image AUROC may itself be partly lighting-assisted; the localization metrics (pixel, PRO) are the more trustworthy ones, and a lighting-normalised run (L2, --normalize) gives 0.965 / 0.994 / 0.956: image AUROC barely moves (-0.006, ~2 sd), so most of the detection is NOT the lighting shortcut, but it cannot be fully excluded.
5. Camera shift tolerance is about 4 px at 256 px scale (1.6% of image) for the fixed threshold; at 8 px FPR is already 0.37.

### Failure gallery (clean test set, results/m6_failure_gallery.png)
At the val-max threshold 41/119 defects are missed (recall 0.655), 1/41 good flagged. Missed by type: thread_side 15/23, manipulated_front 13/24, scratch_head 8/24, thread_top 3/23, scratch_neck 2/25. Missed defects are tiny (0.11-0.40% of the image, ~70-260 pixels at 256 px).
- Of the 41 misses, in 34 (83%) the hottest point of the map IS on the defect: PatchCore localises them, but their score sits below the threshold. Only 7 are "distracted by a hotter normal region". So the dominant failure is threshold calibration, not detection.
- False alarms: the hottest spot is on the screw (thread or neck) for all top-7 good images; i.e. normal rare screw poses (thread against the edge, unusual orientation) look like defects. Same colour scale: false-alarm heat is comparable to missed-defect heat.
- thread_side (the weakest) is a thin, low-contrast flaw on a repeating thread: "different from nearby threads" needs context PatchCore's local patch does not have.

### Cost-based threshold (src/threshold_analysis.py, results/m6_threshold.png)
Assumed (NOT from your factory): missed defect costs 20x a false alarm; prevalence p = 1% / 5% / 20% (MVTec test is 74% defective, unrepresentative, so FPR and FNR are measured separately then weighted by an assumed p).
| rule (uses only good val images or synthetic defects) | thr | FPR | recall | cost p=1% | p=5% | p=20% |
|---|---|---|---|---|---|---|
| val max (current) | 1.191 | 0.024 | 0.655 | 0.093 | 0.368 | 1.398 |
| val 2nd largest | 1.123 | 0.024 | 0.824 | 0.059 | 0.200 | 0.725 |
| val mean + 3 sd | 1.198 | 0.024 | 0.639 | 0.096 | 0.385 | 1.465 |
| synthetic-optimal (p=5%) | 1.193 | 0.024 | 0.647 | 0.095 | 0.376 | 1.431 |
| ORACLE on test (not deployable) | 1.078 | 0.098 | 0.941 | 0.108 | 0.152 | 0.313 |
- The test-oracle threshold (1.078) catches 94% of defects with 10% false alarms, vs 66% / 2% with the val max: with a 20x miss cost the "safe" threshold is far too lenient. The val-2nd-largest rule looks better only because it sits on a noisy step (20 images => the max is one image, a fragile statistic). Do not read it as a better rule.
- Synthetic defects (CutPaste-style patch / thin line made from good val images, none from real defects) are scored far above real ones (median 1.87 vs real 1.26): AUROC 0.993 vs real 0.971. They are too easy, so a threshold optimised on them copies the val-max one (1.193). Honest result: this attempt at a label-free cost-aware threshold failed because the synthetic defects are unrealistically strong; it would need smaller, subtler synthetics.
- At p=5% the current rule gives precision 0.58: ~42% of rejected parts would be good.
- Practical consequence: with 20 good validation images the threshold is a guess. Using a few real labelled defects (even 10) or more good validation images, plus a cost, is needed in production. Not done here (would use test labels).

### Hypotheses for M6 follow-ups (untested)
- Blur/noise fragility: train with augmentation (blur, noise) or add the same augmentations to the bank; or per-image normalisation of the score.
- Background sensitivity: crop to the object / mask the background before scoring (M4a crop-to-screw idea).
- Score calibration: per-image score normalisation by the median of the map.

---
## M7: Demo and latency (fast config: WRN50 layer 2, 256 px; Apple Silicon, batch 1)
Code: src/infer.py (deployment-style Detector: bank kept on device, per-stage timers), src/latency.py -> results/m7_latency.json, src/demo.py (Gradio 6.33, local only 127.0.0.1:7860; `python src/demo.py`).
Demo: upload/pick an image -> anomaly overlay on a FIXED colour scale (same colour = same distance across images), score vs threshold slider, verdict with a "borderline" warning within 10% of the threshold, per-stage latency table, and a "simulate" dropdown that applies the M6 perturbations (blur, noise, brightness, lamp, shift, rotation, background) so the failure modes are visible live.
Checked: deployment path reproduces the research path (max score diff 0 on MPS, 1.2e-6 on CPU, 8 images). Demo end-to-end (1024 px file -> 512 -> 256) differs by ~0.003 in score from the research path (0.891 vs 0.888) because of the two-step resize; immaterial but noted.

| device | preprocess* | backbone (to layer 2) | NN search | postprocess | total median (p95) |
|---|---|---|---|---|---|
| MPS | 0.1 ms | 30.8 | 44.2 | 5.3 | **80.8 ms (83.6)** |
| CPU (8 threads) | 0.0 | 40.9 | 60.3 | 1.4 | **103.1 ms (105.2)** |
*measured on already-256 px images; the demo's 1024->256 resize adds ~1-3 ms. First call after launch is slow (~300 ms, MPS warm-up).
- Bottleneck: nearest-neighbour search (55%) not the CNN. 30,720 bank vectors x 1,024 query patches x 512-d. Levers (untested here): smaller coreset (M5: 1% bank -> 13 MB, 36 ms/img batched, image AUROC 0.949, PRO 0.925 for the L2+3 config), fp16 distances, approximate search. Backbone: only layers up to layer2 are used, so the WRN50 weights beyond layer2 are dead weight (276 MB file) and could be trimmed.
- Batch-1 here (81 ms) is slower per image than batched research numbers (58 ms/img) because nothing is amortised.
- Fits ~12 FPS on MPS. Fine for a 1-part-per-second station, not for a fast line; also a laptop GPU, not an industrial edge device.
- Not done: ONNX/CoreML export (onnx, onnxruntime, coremltools are not installed; would need a download).
- Demo spot check: of the 5 defect examples offered, 4 are flagged and thread_side (score 1.004) is MISSED at the default threshold, consistent with M6 (recall 0.655, thread_side weakest). The demo shows this; it is not hidden.

---
## M8: PRE-REGISTERED anomalib comparison + logical anomaly (written before any anomalib result)
Setup: anomalib 2.9.1 installed in a SEPARATE venv (.venv-anomalib) so the main environment is untouched. Same data (MVTec screw), same 256 px resize (no center crop; anomalib's PatchCore default is resize-only), same ImageNet backbone cache. anomalib only produces maps+scores on the test images (saved to results/anomalib/*.npz); ALL metrics are computed by MY eval.py so numbers are comparable. Models: anomalib PatchCore (WRN50 layer2+3, coreset 10%, defaults otherwise) and PaDiM (anomalib defaults: ResNet18 layers 1-3). Known differences: anomalib trains on all 320 good images (mine 300, 20 held out for threshold); anomalib PatchCore scores with k=9 neighbours re-weighting; PaDiM is a Gaussian-per-position model, not a memory bank. Seed fixed where the API allows; runs are one seed.
H6 (validation of my implementation): anomalib PatchCore lands within 0.02 image AUROC / 0.01 pixel AUROC of mine (0.946 / 0.991). If it is clearly higher (>0.02), my implementation or setup is losing something (this would explain the unresolved gap to the published ~98% screw number) and I investigate before trusting any M5/M6 conclusion.
H7: PaDiM is clearly worse than PatchCore on image AUROC (>0.05 lower).
Logical-anomaly case (no download; built from MVTec screw test-good images): "TWO SCREWS": a second normal screw (taken from another good image, random rotation/position, feathered edge, not overlapping) is pasted in. Every local patch of the extra screw is normal; only the COUNT is wrong. Control "SEAM ONLY": same shape pasted from donor BACKGROUND (no screw): measures how much of any detection is just paste-edge artifacts. 
H8: my PatchCore scores two-screw images mostly by seam artifacts, i.e. AUROC(two screws vs good) is NOT clearly higher than AUROC(seam only vs good). A truly logical detector would have to beat the seam control.

### M8 results so far
PaDiM (anomalib defaults: ResNet18 layers 1-3, one Gaussian per position; 256 px; trained on all 320 good; metrics by my eval.py): image AUROC 0.805, pixel 0.980, PRO 0.904; fit 16 s, 55 ms/img (MPS). H7 supported (0.805 vs my PatchCore 0.946, -0.14). Note anomalib normalises scores to [0,1] with clipping: 3 of 160 images tie at the max score 1.000 (small effect on AUROC). PaDiM is the AE-comparable result: good localisation (pixel 0.98), poor image-level ranking.
Practical note: anomalib PatchCore's coreset selection ran at ~10 it/s => ~55 min estimated for the 32,767 greedy iterations, vs ~2.5 min for my norm-trick implementation on the same machine (45 ms/iter naive vs 4.8 ms/iter, see M3). I started this run in the background without announcing the ~1 h cost first (my slip against the ">5 min: tell the user first" rule), and told the user as soon as I noticed.

### Logical anomaly "TWO SCREWS" (src/logical.py, results/m8_logical.png, m8_logical.json): H8 outcome, with a validity problem
Built from test-good images only; placement succeeded for 23/41 base images (large screws leave little room; 18 skipped).
| | median score | flagged at thr 1.191 | AUROC vs good |
|---|---|---|---|
| good (41) | 0.990 | 2.4% | n/a |
| two screws (23) | 1.604 | 100% | 1.000 |
| SEAM ONLY control (23) | 1.788 | 100% | 1.000 |
AUROC(two screws vs seam-only) = 0.006: in almost every pair the seam-only control scores HIGHER than the image with the extra screw (I did not count pairs individually). The heat peak lies on the pasted region in 23/23 for both.
Interpretation: H8 supported in the sense that the extra-screw images are not distinguished from the control. But the test is NOT a clean logical-anomaly test: even after one fix (tight mask + background brightness matching), the pasted region keeps a visible halo / texture mismatch (see figure), and the map highlights the whole halo, not the screw. So all that is shown is that PatchCore flags paste artifacts; whether it would notice a wrong COUNT of otherwise perfect screws is NOT tested. Expectation from the method (not shown here): a patch-level nearest-neighbour model has no mechanism for counting or arrangement, because each patch of a second normal screw looks normal. A real test needs a real logical dataset (MVTec LOCO is a multi-GB download, not requested) or a cleaner synthetic composite (e.g. same-background rig photos with a physically placed second screw).

### anomalib PatchCore (same data/backbone/layers/coreset; k=9 re-weighting; trained on all 320 good; metrics by my eval.py)
| method (screw, 256 px) | image AUROC | pixel AUROC | PRO | fit | inference |
|---|---|---|---|---|---|
| mine, WRN50 L2+3, 10% coreset (3 seeds) | 0.946 +/- 0.003 | 0.991 | 0.947 | 145 s | 99 ms (batched) |
| anomalib PatchCore, same settings | 0.962 | 0.989 | 0.941 | 3424 s (57 min) | 249 ms/img (predict loop) |
| anomalib PaDiM (ResNet18 L1-3) | 0.805 | 0.980 | 0.904 | 16 s | 55 ms |
| mine, fast config (L2, 256) | 0.971 | 0.994 | 0.961 | 139 s | 58 ms (batched), 81 ms (batch 1) |
H6 SUPPORTED: anomalib PatchCore is within the pre-registered band (image +0.016 < 0.02; pixel -0.002; PRO -0.006). My from-scratch implementation reproduces the reference implementation to within about 1.6 points of image AUROC, which is ~5 seed-sds (0.003): a small, real, unexplained difference in anomalib's favour on image AUROC (candidates, untested: k=9 score re-weighting, 20 extra training images). It is not the cause of the gap to the published ~98% on screw (anomalib itself gets 0.962), so that gap comes from elsewhere (evaluation details, resolution; unresolved).
Caveats: anomalib scores are normalised and clipped to [0,1]: 16/160 images tie at the maximum 1.000 (AUROC counts ties as half; effect likely small but real). Single seed. Fit times compare different implementations on the same Mac (my coreset loop uses a norm-trick matvec, anomalib's is ~10x slower per iteration), not the algorithms.
H7 SUPPORTED (PaDiM -0.14 image AUROC). My fast config (L2) beats both anomalib models on this part, but it was chosen on the test set (M5 caveat); the anomalib runs were not tuned at all.

## M8 status: complete (anomalib comparison done; logical case inconclusive because the synthetic composite is not clean).

---
## M7b: CoreML export (fast config; coremltools 9.0 installed with the user's OK into the main .venv; torch 2.15 is newer than the 2.7 coremltools has been tested with, so every claim below was verified by running)
Code: src/export_coreml.py (export), src/coreml_check.py (parity/latency). Models: results/models/screw_L2_256_{fp32,fp16}.mlpackage (76 MB / 38 MB, git-ignored; recreate with `python src/export_coreml.py`).
One model does everything: image (256x256 RGB) -> WRN50 up to layer2 -> 3x3 pool -> distances to the baked-in 30,720x512 memory bank -> min -> bilinear upsample -> Gaussian blur (sigma 4, symmetric padding as scipy) -> outputs anomaly_map and score. Decision threshold stays 1.191 outside the model. Not included: resizing from the camera resolution and the threshold.
Checked on all 160 MVTec screw test images against the PyTorch deployment path (src/infer.py):
| precision / compute units | median ms (p95) | max abs score diff | image AUROC | decision flips at thr 1.191 |
|---|---|---|---|---|
| PyTorch MPS (reference, M7) | 81 | 0 | 0.9713 | 0 |
| fp32 CPU only | 61.5 (121) | <1e-4 | 0.9713 | 0 |
| fp32 CPU+GPU | 36.4 (40) | <1e-4 | 0.9713 | 0 |
| fp32 ALL (incl. Neural Engine) | 36.8 (38) | <1e-4 | 0.9713 | 0 (pixel 0.9944, PRO 0.9607 = same as PyTorch) |
| fp16 CPU only | 29.1 (32) | 0.220 | 0.9633 | **14** |
| fp16 CPU+GPU | 30.4 (32) | 0.0023 | 0.9712 | 0 |
| fp16 ALL | 27.3 (32) | 0.0067 | 0.9711 | 0 (pixel 0.9944, PRO 0.9610) |
Findings
1. CoreML is 2-3x faster than my PyTorch/MPS path (81 ms -> 27-37 ms per image) with identical accuracy in fp32. Caveat: these timings include Python-side predict overhead; PyTorch's 81 ms includes numpy pre/post-processing, so the comparison is end-to-end-ish, not kernel-to-kernel.
2. BUG FOUND IN TESTING (not obvious): the first export returned an all-zero anomaly map on the CPU-only backend and on fp16+Neural Engine (image AUROC 0.500, 79 decision flips), while the GPU path was exact. Cause isolated by bisecting: features and distance matrix were correct; any reduce min/max over the (1024 x 30,720) distance tensor returned 0 on the CPU backend. Replacing the reduction by topk(k=1) fixed every backend. Without the parity check across compute units this would have shipped silently, since CoreML picks the compute unit at runtime. Root cause inside CoreML not investigated.
3. fp16 is NOT free on every backend: with the norm-trick distance (|a|^2+|b|^2-2ab) fp16 cancellation errors on CPU-only flip 14/160 decisions (AUROC 0.9633) while GPU/ANE fp16 stay within 0.007. For a deployment that cannot pin compute units, use fp32 (same speed class on GPU/ANE: 36 ms) or pin fp16 to GPU/ALL.
4. Tested only on this Mac (Apple Silicon) and macOS target 13. Not tested on iOS or Intel. ONNX export still not done.
Not wired into the Gradio demo (demo uses the PyTorch path).

---
## M7c: ONNX export (fast config; onnx 1.23.2, onnxruntime 1.32.0, onnxscript 0.7.2 installed with the user's OK)
Code: src/deploy_model.py (the shared export graph, now used by both exporters), src/export_onnx.py (export + verification), results/m7_onnx_check.json. Model: results/models/screw_L2_256.onnx (147 KB graph) + screw_L2_256.onnx.data (80 MB weights and memory bank), opset 18, git-ignored. BOTH files must stay in the same folder. Input `image` float32 (1,3,256,256) RGB in [0,1] (no 0-255 scaling inside, unlike the CoreML model); outputs `anomaly_map`, `score`. Uses a plain min-reduction (not the topk workaround CoreML needed); onnx.checker passes.
Verified on all 160 test images against the PyTorch path:
| onnxruntime provider | median ms (p95) | max abs score diff | image AUROC | pixel / PRO | decision flips at 1.191 |
|---|---|---|---|---|---|
| CPU | 151.6 (176) | <1e-5 | 0.9713 | 0.9944 / 0.9607 | 0 |
| CoreML (GPU/ANE via ORT; 78 of 84 graph nodes offloaded, 5 partitions) | 78.7 (91) | 0.0019 | 0.9713 | 0.9944 / 0.9608 | 0 |
Findings
1. Same accuracy: exports are faithful (identical AUROC, no flipped decisions). No CPU reduce bug here (min works in onnxruntime), the CoreML issue was specific to CoreML's CPU backend.
2. Speed is NOT a win on this Mac: ORT CPU 152 ms is slower than PyTorch on CPU (103 ms, M7) and the native CoreML export (27-37 ms); ORT's CoreML provider (79 ms) is about equal to PyTorch/MPS (81 ms) and 2x slower than native CoreML because the graph is split into 5 partitions with 6 nodes staying on CPU. ONNX is for portability (Linux/Windows/CUDA, other runtimes), not for speed on Apple Silicon. Not tested on any non-Mac machine or with other providers (CUDA, TensorRT, OpenVINO).
3. Only fp32; no quantisation, no dynamic batch (batch fixed at 1, 256x256).
Refactor note: moving the graph into src/deploy_model.py changed export_coreml.py; I re-exported CoreML and spot-checked scores (0.8882, 1.0582, 0.8901 on CPU-only and all units; same as the research path); I did not rerun the full 160-image CoreML check.

### M7d: CoreML wired into the demo
src/infer.py: new CoreMLDetector (same interface as Detector; fp32 model, compute units ALL, the configuration verified identical to PyTorch in M7b). src/demo.py: a backend selector (CoreML default when results/models/screw_L2_256_fp32.mlpackage exists, else PyTorch only), both detectors warmed up at launch (first call otherwise 3-10x slower: 190 ms CoreML, 448 ms PyTorch seen in the browser), threshold and heatmap scale shared.
Checked: demo --selftest on 6 images x 2 backends gives identical scores and verdicts (e.g. 0.891, 1.063, 0.896, 1.313, 1.372, 1.401); backend switch exercised in the browser UI and through the Gradio API. Latency through the live demo (warm, one image): CoreML 49.9 ms vs PyTorch/MPS 70.0 ms total. That is a smaller gap than the benchmark (37 vs 81 ms) because the demo path adds resizing and the single-call timings are noisy; I measured one image 3 times, not a distribution.

---
## M7e: ONNX with a dynamic batch dimension
Code: src/deploy_model.py (`Full(dynamic_batch=True)`), src/export_onnx.py (now exports a batch axis, min 1, max 64), results/m7_onnx_check.json. Input `image` (batch,3,256,256), outputs `anomaly_map` (batch,1,256,256) and `score` (batch,). To keep memory bounded the memory-bank search runs in 8 chunks of 3,840 bank vectors (a naive version would need B x 1024 x 30,720 floats = 126 MB per image for the distance matrix; chunked: 16 MB per image). The fixed-batch-1 graph used by CoreML is unchanged (checked in PyTorch: dynamic B=1 and B=3 give the same scores as fixed batch 1, diff 0.0; map diff 1.2e-6; I did not re-export or re-test CoreML after this edit).
All 160 test images, scored in batches of B (last batch smaller when B does not divide 160, e.g. B=7 and 32), against the PyTorch path:
| provider | B | ms/image (run 2) | images/s | max abs score diff | image AUROC | flips |
|---|---|---|---|---|---|---|
| CPU | 1 | 212 (run 1: 151) | 4.7 | <1e-5 | 0.9713 | 0 |
| CPU | 2 | 253 (202) | 4.0 | <1e-5 | 0.9713 | 0 |
| CPU | 7 | 228 (185) | 4.4 | <1e-5 | 0.9713 (pixel 0.9944, PRO 0.9607) | 0 |
| CPU | 16 | 226 (191) | 4.4 | <1e-5 | 0.9713 | 0 |
| CPU | 32 | 245 (202) | 4.1 | <1e-5 | 0.9713 | 0 |
| CoreML provider | 1 | 96 (83) | 10.5 | 0.0029 | 0.9711 | 0 |
| CoreML provider | 2 | 90 (77) | 11.1 | 0.0029 | 0.9711 | 0 |
| CoreML provider | 7 | 107 (148) | 9.3 | 0.0029 | 0.9711 (pixel 0.9944, PRO 0.9608) | 0 |
| CoreML provider | 16 | 848 (run 1 only) | 1.2 | 0.0029 | 0.9711 | 0 |
| CoreML provider | 32 | did not finish (run 1 was stopped) | - | - | - | - |
Findings
1. Correct: dynamic batching gives the same scores for every batch size (CPU exactly, CoreML provider within 0.003, no decision flips).
2. NO throughput gain, honestly: per-image time does not fall with batch size (CPU gets slightly worse, ~150-210 ms at B=1 to ~190-245 ms at B=16-32). The work is already dominated by a large matrix multiplication per image (1024 x 512 by 512 x 30,720), so batching has nothing left to amortise on this CPU; chunking the bank search may add a little cost. Batching is useful for API convenience (one call for many images), not for speed here. Another machine (GPU with CUDA) may behave differently: untested.
3. onnxruntime's CoreML provider is bad at larger batches: 848 ms/image at B=16 (about 9x slower than B=2) and B=32 did not finish in ~9 minutes (the run was killed when the session was interrupted; cause not investigated, likely a recompile/fallback for each new input shape). For Apple hardware use batch <= 7 with that provider, or the native CoreML model (batch 1).
4. Run-to-run noise is large (CPU B=1: 151 ms in run 1, 212 ms in run 2, same code and machine; other apps were running). Treat latencies as +/-30%; the correctness results are exact in both runs.

---
## M9: PRE-REGISTERED robustness fix for blur and noise (written before any M9 result)
Problem (M6): fast config (WRN50 layer 2, 256 px, 10% coreset), threshold 1.191 from 20 clean good images. Blur sigma 1 and noise sd 5 put the false-alarm rate at 100%; image AUROC falls to 0.65 (blur 1) and 0.93/0.67 (noise 5/10). Cause hypothesis: the bank holds only sharp/clean patches, so every patch of a blurred/noisy image is "unfamiliar" and the whole map shifts up.
Fixes tried (exactly these 3, decided now; anything else later is labelled post-hoc):
 (1) NORM: per-image score normalisation, score = max(map - median(map)). No refit. Rationale: a global shift is removed; defects cover 0.1-0.4% of the image so the median is not the defect. Risk: also removes real global change.
 (2) AUG-MIX: refit with each of the 300 training images used ONCE with a random condition: 1/3 clean, 1/3 blur (sigma ~ U(0.3, 2.0)), 1/3 noise (sd ~ U(3, 15)); same 10% coreset ratio (bank size 30,720).
 (3) AUG-3X: refit with each training image used 3 times (clean + one blurred + one noisy, same ranges) = 900 images; coreset size FIXED at 30,720 (ratio 3.33%) so the bank and inference cost stay unchanged.
 plus NORM applied on top of AUG-MIX and AUG-3X (evaluated for all 3 models, giving 6 rows incl. the baseline raw and baseline NORM).
Rules: augmentation uses TRAIN good images only (never test); noise seeds in training differ from the test noise seed; threshold for every row = max score of the same 20 held-out CLEAN good images under that row's own score definition (no perturbed validation images, so the threshold is not tuned to the test conditions). Test levels sigma 3 and noise sd 20/40 lie OUTSIDE the training range (generalisation check).
Test conditions (14): clean; blur 0.5/1/2/3; noise 5/10/20/40; and a regression set brightness x1.2, lamp 0.3, camera shift 8px, rotation 15deg, background dark (which these fixes are not expected to help).
Hypotheses:
 H9 NORM alone brings blur-1 and noise-5/10 false-alarm rate below 20% and image AUROC above 0.85, but does not help sigma 3 / sd 40.
 H10 AUG-3X restores image AUROC >= 0.90 and FPR <= 20% for blur sigma <= 2 and noise sd <= 10, at a clean cost <= 0.01 image AUROC and <= 0.02 PRO.
 H11 AUG-MIX is between baseline and AUG-3X (same bank size must cover more conditions); extrapolation to sigma 3 / sd 40 is poor for all.
 H12 No row improves rotation, background swap or brightness x1.2 (regression set unchanged within noise or worse).
Cost: AUG-MIX fit ~2.5 min, AUG-3X ~7 min (coreset cost grows with the number of input patches), evaluation ~3 min per model.

### M9 RESULTS (results/m9_robust.csv, m9_robust.png; fits: AUG-MIX 147 s, AUG-3X 343 s vs 135 s baseline; bank size and inference cost unchanged)
Image AUROC / false-alarm rate on the 41 good test images at each row's own clean-validation threshold:
| condition | baseline | baseline+NORM | AUG-MIX | AUG-3X | AUG-3X+NORM |
|---|---|---|---|---|---|
| clean | .971 / .02 | .968 / .02 | .935 / .00 | .959 / .05 | .958 / .05 |
| blur 0.5 | .960 / .02 | .957 / .00 | .924 / .00 | .945 / .05 | .944 / .02 |
| blur 1 | .648 / 1.00 | .647 / .73 | .883 / .07 | .920 / .10 | .920 / .07 |
| blur 2 | .485 / 1.00 | .504 / 1.00 | .778 / .20 | .881 / .07 | .882 / .07 |
| blur 3 (outside training range) | .422 / 1.00 | .429 / 1.00 | .593 / .88 | .687 / 1.00 | .703 / .88 |
| noise 5 | .928 / 1.00 | .936 / .00 | .882 / .20 | .938 / .07 | .942 / .05 |
| noise 10 | .669 / 1.00 | .657 / .07 | .866 / .15 | .944 / .05 | .949 / .02 |
| noise 20 (outside) | .393 / 1.00 | .391 / .80 | .672 / .88 | .760 / .85 | .766 / .27 |
| noise 40 (outside) | .377 / 1.00 | .603 / .80 | .461 / 1.00 | .452 / 1.00 | .629 / 1.00 |
| brightness x1.2 | .992 / .00 | .952 / .00 | .975 / .05 | .986 / .07 | .949 / .05 |
| lamp 0.3 | .999 / .10 | .999 / .05 | .998 / .10 | .999 / .24 | .999 / .07 |
| camera shift 8 px | .795 / .37 | .785 / .32 | .793 / .24 | .783 / .51 | .781 / .41 |
| rotate 15 deg | .598 / 1.00 | .612 / 1.00 | .662 / .98 | .639 / 1.00 | .653 / 1.00 |
| background dark | .673 / 1.00 | .661 / .00 | .704 / 1.00 | .708 / 1.00 | .711 / .02 |
Clean localisation: pixel AUROC .994 / .994 / .993 / .994; PRO .961 / .961 / .956 / .961 (AUG-3X PRO = baseline). Clean recall at the threshold: baseline .655, AUG-MIX .622, AUG-3X .748.
Hypothesis check
- H9 (NORM alone) PARTLY WRONG: NORM fixes the CALIBRATION for noise (sd 5: FPR 1.00 -> 0.00, AUROC .936; sd 10: FPR .07) but not the ranking at sd 10 (AUROC .657), and not blur (sigma 1: FPR still .73, AUROC .65). Cheap, no refit, no clean cost (-0.003), but a median shift does not repair features that are genuinely degraded.
- H10 (AUG-3X) MOSTLY SUPPORTED: blur sigma 1: AUROC .920 FPR .10; sigma 2: .881 / .07 (just under my 0.90 target); noise 5/10: .938 / .944 with FPR .07 / .05. Clean cost: image AUROC -0.012 (slightly over my 0.01 allowance; seed noise is ~0.003 so it is real), PRO unchanged (.961), clean recall at threshold even higher (.748).
- H11 SUPPORTED: AUG-MIX (one random condition per image) is clearly worse than AUG-3X on every degraded condition AND on clean (.935, a 0.036 cost, PRO .956): the 30,720-patch bank spreads its capacity over conditions instead of adding to it. All rows fail outside the training range (blur 3, noise 20/40: AUROC <= .77, FPR >= .85 without NORM).
- H12 MOSTLY SUPPORTED: nothing fixes camera shift (.78-.80, FPR .24-.51) or rotation (.60-.68, FPR ~1.0; a small AUROC gain of 0.04-0.08 that I did not predict, still unusable). Brightness x1.2: NORM LOSES ranking (.992 -> .949/.906). Unexpected side effect: NORM turns the false-alarm rate under a dark-background swap from 1.00 to 0.00-0.02 while AUROC stays ~0.7, i.e. it removes the global shift but not the wrong anomaly maps (the map still points at the background, M6).
Conclusions
1. Best fix tested: AUG-3X (+NORM for calibration): blur sigma <= 2 and noise sd <= 10 go from "reject everything" (FPR 1.00) to FPR .02-.10 with AUROC .88-.95, at +208 s fit and no inference cost. It buys robustness only inside the augmented range; a model trained on sigma <= 2 blur does not extrapolate to sigma 3 and sd 20+.
2. It costs ~0.012 clean image AUROC. The honest trade: a robust model for a rig where blur/noise vary a bit, the sharp model if conditions are controlled.
3. Per-image NORM is a cheap calibration patch for global shifts (noise, dark background), harmful for brightness changes that carry the signal (M6 lighting confound), and should not be used alone.
Caveats: one seed per model; augmentation drawn once; test noise realisation fixed (seed 0, as in M6); FPR resolution is 1/41 = 0.024; thresholds come from 20 clean good images so a threshold shift of one image moves FPR visibly (e.g. AUG-3X clean FPR .05 = 2 images); the test levels were fixed before the run. The training-range boundary was chosen by me (sigma <= 2, sd <= 15) in advance; nothing was tuned on test.

---
## M10: PRE-REGISTERED "crop to the screw" for background swaps and camera shift (written before any M10 result)
Problem (M6): background swaps destroy the model (pixel AUROC 0.15-0.24, PRO ~0, FPR 1.00; the map lights up the new background) and a camera shift of 8 px at 256 px gives FPR 0.37 / image AUROC 0.80 (16 px: FPR 1.00).
Preprocessing (src/crop.py), applied IDENTICALLY to train, validation and test images before the fast config (WRN50 layer 2, 256 px, 10% coreset, seed 0):
 SEGMENT: local background = median blur (51 px) of the grey image; object = |grey - local bg| > 25, 3x3 closing, largest connected component, 5x5 dilation. (Simple on purpose; no learned segmenter; thresholds fixed now.)
 C1 MASK: pixels outside the object are replaced by a constant grey (the clean-train median background, ~190).
 C2 CENTER: translate the image so the object's centroid is at the image centre (empty area filled with the same constant).
 C3 MASK+CENTER.
Ground-truth masks are translated with the same shift so pixel metrics stay valid. Thresholds for each variant: max score of the 20 clean held-out good images, preprocessed the same way. One seed, no tuning; levels of perturbation = the M6 ones.
Conditions: clean; shift 4/8/16 px; background dark/bright/texture/gradient; regression set blur 1, noise 10, rotation 15 deg, brightness x1.2.
Known in advance: the clean background is BRIGHTER on defective test images than on good ones (M2: background brightness alone gives image AUROC 1.000). Masking the background removes that cue, so a clean image-AUROC DROP is expected, and its size measures how much of the old 0.971 leaned on lighting.
Hypotheses:
 H13 MASK (C1, C3) makes UNIFORM background swaps (dark, bright) harmless: AUROC within 0.03 of that variant's own clean value, FPR <= 0.10. TEXTURE and GRADIENT backgrounds will NOT be fixed by an intensity-threshold segmenter (it will mark parts of the background as object): I expect FPR > 0.3 or AUROC < 0.85 for at least one of them.
 H14 CENTER (C2, C3) removes the shift problem: shift 8 px AUROC >= 0.95 and FPR <= 0.15; shift 16 px also (the screw stays in frame).
 H15 Clean cost of MASK variants: image AUROC drops by 0.01-0.08 (lighting cue removed); PRO and pixel AUROC change by <= 0.02. A drop above 0.08 or an increase would both be reported as surprises.
 H16 No variant helps blur, noise or rotation (those fail for feature reasons, M6/M9); brightness x1.2 might improve for MASK variants because the background no longer carries the gain.
Cost: three fits ~2.5 min each + evaluation ~2-3 min each => ~15 min total.
AMENDMENTS made before any model was fitted or scored (found while checking the segmenter visually on clean images and on swapped backgrounds; only masks/images were looked at, no scores, no labels):
 (a) FILL = 199 (measured clean-train median background, 198.9 +/- 5.8), not the "~190" I wrote; the pre-registered rule (clean-train median) is unchanged.
 (b) The segmenter as pre-registered (median blur 51, 3x3 closing, largest component) left the uniform shaft interior as "background" (the shaft is not different from its local median): the shaft became hollow and filled with background grey, which would erase scratch_neck defects. Fixed by (i) 17x17 elliptical closing instead of 3x3 and (ii) filling the external contour. After the fix the clean masks are solid (area 12.0-12.4% of the image on 12 test images). Thresholds (25, 51 px) unchanged.
 Segmentation quality on swapped backgrounds (12 test images, IoU against the mask found on the clean image; still measured before any model result): dark 0.45, bright 0.87, texture 0.66, gradient 0.92. So dark and texture backgrounds are segmented poorly (dark: the grey halo my own swap_background leaves around the screw plus screw areas darker than the new background; texture: blobs of the texture are marked as object). This was known before the models ran and makes H13 a test of the whole pipeline, not of an ideal segmenter.

### M10 RESULTS (results/m10_crop.csv, m10_crop.png, m10_prep_examples.png; fits ~2.5 min each, bank/inference unchanged; segmentation adds a few ms per image)
Image AUROC / false-alarm rate (pixel AUROC / PRO in brackets) at each variant's own clean-validation threshold:
| condition | none | MASK | CENTER | MASK+CENTER |
|---|---|---|---|---|
| clean | .971/.02 (.994/.961) | .887/.10 (.992/.958) | .934/.07 (.994/.955) | .886/.05 (.993/.958) |
| shift 4px | .936/.02 | .872/.05 | .907/.17 | .886/.05 |
| shift 8px | .795/.37 (.990/.926) | .631/.27 | .849/.37 | .853/.07 (.992/.956) |
| shift 16px | .656/1.00 (.936/.697) | .580/.68 | .591/.98 | .811/.10 (.992/.954) |
| bg dark | .673/1.00 (.181/.000) | .721/1.00 (.865/.532) | .735/1.00 | .746/1.00 (.875/.562) |
| bg bright | .432/1.00 (.200/.000) | .323/1.00 (.935/.737) | .310/1.00 | .381/1.00 (.938/.749) |
| bg gradient | .488/1.00 (.235/.000) | .617/.80 (.962/.841) | .482/1.00 | .673/.68 (.965/.851) |
| bg texture | .500/1.00 (.152/.001) | .459/1.00 (.118/.000) | .496/1.00 | .471/1.00 (.127/.000) |
| rotate 15deg | .598/1.00 (.964/.824) | .698/.27 (.987/.934) | .727/1.00 | .736/.17 (.989/.944) |
| brightness x1.2 | .992/.00 (.952/.769) | .987/.00 (.991/.954) | .972/.10 | .977/.00 (.992/.959) |
| blur 1 / noise 10 | .648 / .669 (FPR 1.00) | .457 / .701 (1.00) | .833 / .801 (.93 / 1.00) | .449 / .795 (.76 / 1.00) |
Clean recall at the threshold: none .655, MASK .319, CENTER .840, BOTH .227 (thresholds 1.19 / 1.36 / 1.15 / 1.42: a max over only 20 images is a noisy statistic).
Hypotheses
- H13 (mask makes uniform background swaps harmless) REFUTED at the image level: dark .72, bright .32 (BELOW chance), FPR 1.00 for both; texture not fixed, as predicted; gradient only partly (FPR .68-.80). But the PIXEL-level collapse is largely repaired: pixel AUROC dark .18 -> .87, bright .20 -> .94, gradient .24 -> .96; PRO 0 -> .53 / .74 / .84 (texture stays at 0.12 / PRO 0). So after masking the map points at the screw again, but the image score is still pushed above the clean threshold. Likely contributors (not isolated): a grey halo that my own swap_background leaves around the screw (included in the mask, different from clean-image shadows; segmentation IoU vs clean mask was only .45 for dark), and object-edge artifacts. Because the swap tool is part of the problem, this result limits what can be said about real tray changes.
- H14 (centering removes the shift problem) PARTLY: CENTER alone does not (shift 8: .849 / FPR .37; shift 16: .591 / FPR .98; my shift fills with replicated edge stripes that centering moves into the frame). MASK+CENTER does fix the DECISIONS: FPR .07 (8 px) and .10 (16 px) vs .37 and 1.00, PRO .956 / .954 vs .926 / .697, and AUROC loses only .03 / .075 relative to its own clean value (none: .18 / .31). It misses my AUROC target (>=.95) mainly because its clean AUROC is only .886.
- H15 (clean cost of masking) CONFIRMED and slightly larger than my range: image AUROC .971 -> .887 (-0.084; I allowed up to 0.08), pixel and PRO unchanged (.992-.993, .958 vs .961). CENTER alone costs .037 (.934). Interpretation consistent with M2 (not proven): about 8 points of the original image AUROC leaned on the background brightness cue (defective images have brighter backgrounds); localisation did not. PRO and pixel AUROC are the numbers to trust on this dataset.
- H16 MIXED: blur/noise not fixed (FPR 0.76-1.00), but unexpectedly CENTER improved blur 1 (.648 -> .833) and noise 10 (.669 -> .801; still FPR 1.00), MASK made blur 1 worse (.457), and MASK helped rotation 15 deg (.598/1.00 -> .698/.27; BOTH .736/.17, PRO .824 -> .944) and brightness x1.2 (PRO .769 -> .954/.959), probably because the replicated-border corners and the bright background of the perturbed images are masked out. Why centering helps blur/noise was not investigated (could be fewer edge patches, or luck: single seed).
Conclusions
1. MASK+CENTER is a real fix for camera shift and (as a side effect) for small rotations and global brightness, at the cost of ~0.085 image AUROC and recall at the val-max threshold (.655 -> .227, partly threshold noise): a trade-off for a rig whose parts move, not a free improvement.
2. Background swaps are NOT fixed at the decision level; at the localisation level they are mostly repaired except for textured backgrounds, where a simple intensity segmenter fails. A learned/saliency segmenter or a calibrated physical rig would be needed (untested).
3. The clean AUROC drop is evidence about the dataset, not only about the method: part of the headline image AUROC (0.97) on MVTec screw reflects the lighting cue.
Caveats: single seed per model; segmenter amended once before any model result (see above); one test-set pass, nothing tuned on test; 41 good images (FPR step .024); background swaps use my own compositing tool (halo); shift uses replicated borders; thresholds from 20 clean images.

---
## M11: PRE-REGISTERED threshold work (written before any M11 result)
Problem (M6): threshold = max score of 20 held-out clean good images (1.191) catches 66% of defects at 2% false alarms; the test-oracle threshold (1.078) catches 94% at 10%. Twenty images make the max a single-image statistic, and the cost-based rule failed because my synthetic defects were far too easy (median score 1.87 vs real 1.26). Assumed costs (NOT your factory's): a missed defect costs 20x a false alarm; defect prevalence p = 1% / 5% / 20% (the MVTec test set is 74% defective and unrepresentative, so FPR and recall are measured separately and weighted by p).
Calibration data available without touching test labels: the 320 train/good images. They cannot simply be scored by a model that was fitted on them (bank patches come from them, scores are biased low). So: 10-fold OUT-OF-FOLD scoring: fold k (32 images) is scored by a fast-config model (WRN50 layer 2, 256 px, 10% coreset, seed 0) fitted on the other 288 images. This gives 320 unbiased good scores (one fit per fold, ~2.5 min each, ~25 min total). Deployed model = the existing 300-image model of M6; the fold models see 288 images, so their scores may be slightly higher (conservative). Diagnostic H21 measures that.
Rules compared (all use only train/good data unless stated; test is touched only to REPORT):
 R0 current: max of the 20 original val images (1.191).
 R1/R2/R3 OOF quantiles of the 320 scores: 95th, 99th percentile, and max.
 R4 OOF mean + 3 sd. R5 peaks-over-threshold: generalised Pareto fitted to scores above the OOF 90th percentile, threshold at 0.5% exceedance.
 R6 k real defects: threshold minimising empirical cost at p=5% on {OOF good scores + k randomly drawn REAL defect scores}, k = 5, 10, 20; evaluated on the REMAINING defects and the test good images; 200 random draws (these test defects are used for calibration in this rule only; they are excluded from that draw's evaluation).
 R7 subtle synthetic defects: made from the 20 val good images (never in a bank): small (60-260 px, i.e. 0.1-0.4% of the image, the size of real defects), low-contrast (+-20 to +-45 grey levels), blurred-edge dents/scratches on the screw; threshold minimising cost at p=5% on {OOF good + synthetic}. Parameters fixed now; ONE generation, no tuning of the generator on any score.
 Oracle: test-optimal threshold (not deployable; a bound).
Hypotheses:
 H17 The R0 threshold is unstable: bootstrap resamples of 20 OOF good scores give thresholds with sd > 0.08 (the interquartile range spans more than the gap between FPR 0% and 10% on test); R1/R2 (320 scores) have sd < 0.03.
 H18 Better calibration alone cannot fix the misses: at the R1/R2 thresholds recall stays within 0.1 of 0.655 (distributions overlap); recall only rises with FPR (cost-optimal at p=5% lies near FPR ~10%).
 H19 R6 with k = 10 real defects: mean expected cost at p=5% within 25% of the oracle's, but with large draw-to-draw spread (sd of cost > 20% of the mean at k=5).
 H20 R7: the synthetic defects' median score lies within 0.25 of the real-defect median (1.26) and their AUROC vs OOF good within 0.03 of the real 0.971 (otherwise the generator failed again and R7 is reported as a failure).
 H21 Fold models (288 images) vs the 300-image model on the same 20 val images: mean score difference < 0.03.

### M11 RESULTS (results/m11_oof.npz, m11_rules.json, m11_threshold.png, m11_cv.log; src/threshold_cv.py, threshold_rules.py)
Out-of-fold scores of the 320 train/good images (10 folds, each model fitted on 288): median 0.967, 95th percentile 1.093, 99th 1.190, max 1.313. For comparison: test good median 0.990 (max 1.207), test defective median 1.262. Test-good vs OOF-good: KS p=0.24, so no significant shift (P(test good > OOF good) = 0.54).
Rules (thresholds from train/good only unless marked; FPR/recall measured on the 41 good / 119 defective test images; costs per part at p = 1% / 5% / 20% with the ASSUMED 20:1 miss:false-alarm cost):
| rule | thr | test FPR | recall | cost p=1% | p=5% | p=20% |
|---|---|---|---|---|---|---|
| R0 max of the 20 val images (current) | 1.191 | .024 | .655 | .093 | .368 | 1.398 |
| R1 OOF 95th percentile | 1.093 | .098 | .899 | .117 | **.194** | **.481** |
| R2 OOF 99th percentile | 1.190 | .024 | .655 | .093 | .368 | 1.398 |
| R3 OOF max of 320 | 1.313 | .000 | .328 | .134 | .672 | 2.689 |
| R4 OOF mean + 3 sd | 1.184 | .024 | .672 | .090 | .351 | 1.330 |
| R5 POT / GPD at 0.5% | 1.243 | .000 | .529 | .094 | .471 | 1.882 |
| R7 subtle synthetic defects (p=5%) | 1.024 | .244 | .983 | .245 | .249 | .262 |
| R6 k=5 real defects (200 draws) | 1.106 +/- .048 | .085 | .855 | .113 | .226 +/- .072 | .649 |
| R6 k=10 | 1.097 +/- .034 | .086 | .882 | .108 | .200 +/- .051 | .542 |
| R6 k=20 | 1.086 +/- .019 | .091 | .912 | .108 | .175 +/- .026 | .424 |
| ORACLE (uses test labels; not deployable) | 1.077 | .098 | .941 | .108 | .152 | .313 |
(accept-everything costs 1.00 at p=5%, reject-everything 0.95.)
Descriptive sensitivity of the OOF-quantile rule (post-hoc, test labels used only to REPORT, not to choose anything): q=90: thr 1.058 FPR .171 recall .950 cost(1/5/20%) .179/.213/.338; q=95: .098/.899, .117/.194/.481; q=97.5: thr 1.128 FPR .024 recall .815, .061/.208/.759; q=99: .093/.368/1.398; q=99.5: .092/.462/1.849.
Hypotheses
- H21 SUPPORTED: on the same 20 val images the 288-image fold models and the 300-image deployed model differ by +0.002 on average (sd 0.016, correlation 0.98), so the OOF distribution transfers to the deployed model.
- H17 SUPPORTED for the old rule, REFUTED for the new one: the max of 20 random good images has sd 0.080 and a 5-95% range of [1.046, 1.313]; across that range the test result swings from FPR 0.20 / recall 0.96 to FPR 0.00 / recall 0.33. But a 99th percentile or max over 320 images is NOT stable either (bootstrap sd 0.046 and 0.042; I predicted < 0.03): extreme-value statistics need far more than 320 images. Quantiles around 90-95% are much more stable, which is part of why R1 does well.
- H18 PARTLY WRONG: the 99th percentile rule (R2) gives exactly the current recall (.655), as predicted; but the 95th percentile (R1) gives recall .899 at FPR .098 (not within 0.1 of .655). Calibration CAN change the picture a lot, because the old threshold sat at the 99th percentile of good scores (R0 = R2: a coincidence of this sample) which with a 20:1 miss cost is too strict unless defects are very rare.
- H19 NEARLY: k=10 real defects gets cost .200 vs oracle .152 (31% above; my target was 25%); k=20: .175 (15% above); k=5 has an sd of 32% of its mean (.226 +/- .072) as predicted. But note R1, which uses NO defect labels, gets .194, as good as k=10. At p=5% with a 20:1 cost the optimum happens to sit near the 95th percentile of good scores, so a handful of real defects adds little over choosing that quantile; at other prevalences the best quantile differs (descriptive table: p=1% prefers q~97.5 (.061), p=20% prefers q~90 (.338)).
- H20 REFUTED (second failure): the new subtle synthetic defects are too WEAK (median score 1.039 vs real 1.262; AUROC vs OOF good .730 vs real .971), the opposite of M6's too-strong ones (1.87). R7's threshold (1.024) gives FPR .244. A synthetic generator whose difficulty matches real defects is not something I could build without peeking at real-defect scores.
Conclusions
1. The old threshold was not "wrong", it was the 99th percentile of the good distribution measured on only 20 images: a single-image statistic (sd 0.08). The better practice is to estimate the good-score distribution with many OOF images and choose a QUANTILE from the cost ratio and expected defect rate; extreme quantiles (99%+, max) stay noisy even with 320 images.
2. With the assumed costs, the 95th percentile (R1) cuts expected cost per part at p=5% from .368 to .194 and at p=20% from 1.40 to .48 (oracle .152 / .313) at the price of ~10% false alarms; at p=1% it is worse than R0 (.117 vs .093), where q~97.5 is best (post-hoc).
3. Costs and prevalence are my assumptions. Without real values the quantile choice cannot be justified, only illustrated.
4. Real defects help modestly (k=20 gets within 15% of the oracle) but not more than a sensible quantile at this cost ratio; synthetic defects failed again.
Caveats: 41 good test images (one image = 0.024 of FPR, so R1's realised FPR .098 vs target .05 is 4 vs ~2 images, not significant); single dataset and seed; one cost ratio (20:1) examined; the sensitivity table was examined on test labels and must not be read as a tuned result; the demo still uses 1.191 (unchanged).

### M11 follow-up: demo default threshold changed (2026-12-14)
At the user's request the demo/`Detector`/`CoreMLDetector` default threshold is now **1.093** (95th percentile of the 320 out-of-fold good scores), read from `threshold_default` in `results/m6_config.json`. The old value (1.191, `threshold_val_max`) stays in the file and is still reachable with the slider. Expected effect on the 160 test images: false alarms 2.4% -> 9.8%, recall 0.655 -> 0.899. Costs behind the choice (miss = 20x false alarm, 5% defects) are assumptions. `demo.py --selftest` passes on both backends (scores unchanged, threshold 1.093). Earlier M6/M9/M10 results used fixed 1.191 and are not re-run.
