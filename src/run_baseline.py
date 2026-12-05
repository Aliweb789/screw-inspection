"""Usage: python src/run_baseline.py --method ae|global [--size 256 --seed 0 ...]. Saves config, metrics, scores."""
import argparse, json, time, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, baselines as B, eval as E

p = argparse.ArgumentParser()
p.add_argument("--method", required=True, choices=["ae", "global"])
p.add_argument("--root", default="data/mvtec_screw/screw"); p.add_argument("--size", type=int, default=256)
p.add_argument("--seed", type=int, default=0); p.add_argument("--n_val", type=int, default=20)
p.add_argument("--epochs", type=int, default=60); p.add_argument("--latent_ch", type=int, default=32)
p.add_argument("--normalize", action="store_true", help="per-image median-brightness normalisation")
p.add_argument("--backbone", default="wide_resnet50_2"); p.add_argument("--name", default=None)
a = p.parse_args()
name = a.name or f"{a.method}_s{a.size}_seed{a.seed}"; out = Path("results/runs") / name; out.mkdir(parents=True, exist_ok=True)
cfg = vars(a) | {"git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}
json.dump(cfg, open(out / "config.json", "w"), indent=1)

cache = Path(a.root).parent / "cache"
tr_img, _, _, _, _ = data.load_arrays(a.root, "train", a.size, cache)
te_img, te_lab, te_types, te_mask, _ = data.load_arrays(a.root, "test", a.size, cache)
if a.normalize: tr_img, te_img = data.normalize_brightness(tr_img), data.normalize_brightness(te_img)
fit_idx, val_idx = data.split_train_val(len(tr_img), a.n_val, a.seed)
fit, val = tr_img[fit_idx], tr_img[val_idx]
assert te_lab.sum() > 0 and len(set(fit_idx) & set(val_idx)) == 0
print(f"fit on {len(fit)} good, validate on {len(val)} good, test on {len(te_img)} ({te_lab.sum()} defective)")

t0 = time.time(); maps = None
if a.method == "ae":
    model = B.train_ae(fit, a.epochs, latent_ch=a.latent_ch, seed=a.seed)
    train_s = time.time() - t0
    te_maps, val_maps = B.ae_maps(model, te_img), B.ae_maps(model, val)
    te_scores, val_scores, maps = te_maps.max((1, 2)), val_maps.max((1, 2)), te_maps
    np.save(out / "recon_example.npy", model.eval()(B.to_tensor(te_img[:8]).to(B.get_device())).detach().cpu().numpy())
else:
    emb_fit = B.global_embed(fit, a.backbone); train_s = time.time() - t0
    te_scores = B.knn_score(emb_fit, B.global_embed(te_img, a.backbone))
    val_scores = B.knn_score(emb_fit, B.global_embed(val, a.backbone))

m = E.evaluate(te_labels := te_lab, te_scores, te_mask if maps is not None else None, maps, te_types)
thr = float(val_scores.max())          # threshold chosen on held-out GOOD validation images only
m["threshold_val_max"] = thr
m["test_false_alarm_rate"] = float((te_scores[te_lab == 0] > thr).mean())
m["test_defect_recall"] = float((te_scores[te_lab == 1] > thr).mean())
m["seconds_fit"] = round(train_s, 1)
json.dump(m, open(out / "metrics.json", "w"), indent=1)
np.savez(out / "scores.npz", scores=te_scores, labels=te_lab, types=np.array(te_types), val_scores=val_scores)
if maps is not None: np.save(out / "test_maps.npy", maps.astype("float16"))
print(json.dumps({k: v for k, v in m.items() if k != "per_type"}, indent=1))
for t, d in m["per_type"].items(): print(f"  {t:18s}", {k: round(v, 3) for k, v in d.items()})
