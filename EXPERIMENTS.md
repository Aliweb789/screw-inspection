# EXPERIMENTS

Log of every run: config, metrics, observations.

## M1: data facts (MVTec AD `screw`, CC BY-NC-SA 4.0, non-commercial use)
- Images 1024x1024, single-channel grayscale. Train: 320 good. Test: 41 good + 119 defective (160 total).
- Defect types: manipulated_front 24, scratch_head 24, scratch_neck 25, thread_side 23, thread_top 23.
- Defect area: median 0.25-0.52% of the image per type (min ~0.10%, max ~1.0%): ~1-10k pixels of ~1M.
- Screw pose is random (arbitrary rotation and position), unlike a fixed-fixture rig.
- Train mean intensity varies 170-200: mild lighting variation even within good images.
- Figure: results/m1_samples.png
