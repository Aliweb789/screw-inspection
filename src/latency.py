"""M7 latency report: single image (batch 1), warm-up excluded, median and p95 over N runs, per stage, MPS vs CPU.
Also checks that the deployment path reproduces the research path's scores (so the speed numbers are for the SAME model)."""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data
from src.infer import Detector
from src.patchcore import load_model

ROOT = "data/mvtec_screw/screw"; N = 40
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
raw = [data.load_image(p) if hasattr(data, "load_image") else None for p in []]
paths = data.list_split(ROOT, "test") if hasattr(data, "list_split") else None
res = {}
for dev in ("mps", "cpu"):
    torch.set_num_threads(8) if dev == "cpu" else None
    det = Detector(dev)
    # parity: deployment path vs research path on 8 images (images already 256 -> prepare() is a no-op resize)
    ref = load_model("results/models/screw_L2_256.pt", log=lambda *a: None).score(te[:8])[1]
    mine = np.array([det(te[i])[2] for i in range(8)]); print(f"[{dev}] max |score diff| vs research path: {np.abs(ref - mine).max():.2e}")
    for i in range(5): det(te[i])
    rows = [det(te[i % len(te)])[3] for i in range(N)]
    res[dev] = {k: dict(median_ms=1000 * float(np.median([r[k] for r in rows])), p95_ms=1000 * float(np.percentile([r[k] for r in rows], 95))) for k in rows[0]}
    print(f"[{dev}] " + " | ".join(f"{k} {v['median_ms']:.1f} (p95 {v['p95_ms']:.1f})" for k, v in res[dev].items()), flush=True)
    print(f"[{dev}] bank {det.bank.shape[0]} x {det.bank.shape[1]} = {det.bank.numel()*4/1e6:.0f} MB; weights ~{sum(p.numel() for p in det.fx.net.parameters())*4/1e6:.0f} MB (full WRN50, only up to layer2 is used)")
json.dump(res, open("results/m7_latency.json", "w"), indent=1)
