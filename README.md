# Screw inspection with PatchCore (from scratch)

Work in progress.

## Data attribution
Benchmark images (e.g. `results/m1_samples.png`) come from the MVTec AD dataset, Bergmann et al., CVPR 2019 / IJCV 2021, licensed CC BY-NC-SA 4.0 (non-commercial use only). The dataset itself is not redistributed here; download it from https://www.mvtec.com/company/research/datasets/mvtec-ad

## Demo (Milestone 7)
`python src/demo.py` then open http://127.0.0.1:7860. Requires `results/models/screw_L2_256.pt` (created by `python src/stress_test.py`). Latency report: `python src/latency.py`.
