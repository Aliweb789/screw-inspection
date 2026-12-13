"""python src/run_patchcore.py [--normalize] [--coreset 0.1] [--layers 2 3] [--size 256] [--n_train N] [--name X]"""
import argparse, json, time, subprocess, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E
from src.patchcore import PatchCore

p = argparse.ArgumentParser()
p.add_argument("--root", default="data/mvtec_screw/screw"); p.add_argument("--size", type=int, default=256)
p.add_argument("--seed", type=int, default=0); p.add_argument("--n_val", type=int, default=20)
p.add_argument("--n_train", type=int, default=None, help="use only the first N fit images (few-shot ablation)")
p.add_argument("--backbone", default="wide_resnet50_2"); p.add_argument("--layers", type=int, nargs="+", default=[2, 3])
p.add_argument("--out_dim", type=int, default=1024); p.add_argument("--pool", type=int, default=3)
p.add_argument("--coreset", type=float, default=0.1); p.add_argument("--sigma", type=float, default=4)
p.add_argument("--backend", default="torch"); p.add_argument("--normalize", action="store_true")
p.add_argument("--subset_seed", type=int, default=None, help="random (not first-N) subset for --n_train")
p.add_argument("--center_crop", type=int, default=None, help="after resizing to --size, centre-crop to this many px")
p.add_argument("--no_maps", action="store_true", help="do not save test maps (ablations)")
p.add_argument("--name", default=None)
a = p.parse_args()
name = a.name or f"patchcore_s{a.size}_L{''.join(map(str, a.layers))}_c{a.coreset}{'_norm' if a.normalize else ''}_seed{a.seed}"
out = Path("results/runs") / name; out.mkdir(parents=True, exist_ok=True)
json.dump(vars(a) | {"git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()},
          open(out / "config.json", "w"), indent=1)
torch.manual_seed(a.seed); np.random.seed(a.seed)

cache = Path(a.root).parent / "cache"
tr, _, _, _, _ = data.load_arrays(a.root, "train", a.size, cache)
te, lab, types, mask, _ = data.load_arrays(a.root, "test", a.size, cache)
if a.normalize: tr, te = data.normalize_brightness(tr), data.normalize_brightness(te)
fit_i, val_i = data.split_train_val(len(tr), a.n_val, a.seed)
if a.n_train:
    fit_i = np.sort(np.random.default_rng(a.subset_seed).permutation(fit_i)[:a.n_train]) if a.subset_seed is not None else fit_i[:a.n_train]
if a.center_crop:
    c = (a.size - a.center_crop) // 2; sl = (slice(None), slice(c, c + a.center_crop), slice(c, c + a.center_crop))
    tr, te, mask = tr[sl], te[sl], mask[sl]
assert not set(fit_i) & set(val_i)
fit, val = tr[fit_i], tr[val_i]
print(f"{name}: fit {len(fit)} good | val {len(val)} good | test {len(te)} ({lab.sum()} defective)")

t0 = time.time()
pc = PatchCore(a.backbone, a.layers, a.out_dim, a.coreset, a.pool, a.sigma, a.backend, a.seed).fit(fit)
t_fit = time.time() - t0
t0 = time.time(); maps, scores = pc.score(te); t_inf = (time.time() - t0) / len(te)
_, val_scores = pc.score(val)

m = E.evaluate(lab, scores, mask, maps, types)
thr = float(val_scores.max())
m.update(threshold_val_max=thr, test_false_alarm_rate=float((scores[lab == 0] > thr).mean()),
         test_defect_recall=float((scores[lab == 1] > thr).mean()), seconds_fit=round(t_fit, 1),
         ms_per_image_inference=round(1000 * t_inf, 1), grid=list(pc.grid), n_fit=int(len(fit)), bank_patches=len(pc.bank), bank_mb=round(pc.bank.numel() * 4 / 1e6, 1))
json.dump(m, open(out / "metrics.json", "w"), indent=1)
np.savez(out / "scores.npz", scores=scores, labels=lab, types=np.array(types), val_scores=val_scores)
if not a.no_maps: np.save(out / "test_maps.npy", maps.astype("float16"))
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "per_type"}, indent=1))
for t, d in m["per_type"].items(): print(f"  {t:18s}", {k: round(v, 3) for k, v in d.items()})
