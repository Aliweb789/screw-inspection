"""M11 step 2: compare threshold rules. Needs results/m11_oof.npz (threshold_cv.py), results/m6_clean_test.npz, results/models/screw_L2_256.pt.
python src/threshold_rules.py -> results/m11_rules.json, results/m11_threshold.png"""
import sys, json
from pathlib import Path
import numpy as np, cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import genpareto
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E
from src.patchcore import load_model
from src.crop import segment

CFN, CFP, PS, PMAIN = 20.0, 1.0, (0.01, 0.05, 0.20), 0.05
ROOT = "data/mvtec_screw/screw"; rng = np.random.default_rng(11)
tr, _, _, _, _ = data.load_arrays(ROOT, "train", 256, Path(ROOT).parent / "cache"); _, val_i = data.split_train_val(len(tr), 20, 0)
oof = np.load("results/m11_oof.npz")["scores"]; assert not np.isnan(oof).any()
z = np.load("results/m6_clean_test.npz"); sc, lab, vs300 = z["scores"], z["labels"], z["val_scores"]; good, bad = sc[lab == 0], sc[lab == 1]
print(f"OOF good (n=320): median {np.median(oof):.3f} 95th {np.percentile(oof,95):.3f} 99th {np.percentile(oof,99):.3f} max {oof.max():.3f} | test good median {np.median(good):.3f} max {good.max():.3f} | test defect median {np.median(bad):.3f}")
# H21: same 20 val images, 288-image fold models vs the 300-image deployed model
d21 = oof[val_i] - vs300; print(f"H21 val images: OOF(288-img models) minus 300-img model: mean {d21.mean():+.3f} sd {d21.std():.3f}; per-image corr {np.corrcoef(oof[val_i], vs300)[0,1]:.2f}")

def cost(fpr, rec, p): return p * CFN * (1 - rec) + (1 - p) * CFP * fpr
def at(t): fpr, rec = float((good > t).mean()), float((bad > t).mean()); return dict(thr=float(t), fpr=fpr, recall=rec, **{f"cost_p{p}": cost(fpr, rec, p) for p in PS})
ts = np.linspace(0.8, 2.0, 1201); cost_grid = np.array([cost((good > t).mean(), (bad > t).mean(), PMAIN) for t in ts]); t_or = ts[np.argmin(cost_grid)]

# H17: instability of the 20-image max vs larger calibration sets (bootstrap-free: random subsets of the 320 OOF scores)
sub20 = np.array([rng.choice(oof, 20, replace=False).max() for _ in range(2000)]); q99 = np.array([np.percentile(rng.choice(oof, 320, replace=True), 99) for _ in range(2000)]); mx = np.array([rng.choice(oof, 320, replace=True).max() for _ in range(2000)])
print(f"H17 threshold variability: max-of-20 draws: mean {sub20.mean():.3f} sd {sub20.std():.3f} 5-95% [{np.percentile(sub20,5):.3f}, {np.percentile(sub20,95):.3f}] | 99th pct of 320 (bootstrap): sd {q99.std():.3f} | max of 320 (bootstrap): sd {mx.std():.3f}")
print(f"   test FPR / recall across the 5-95% range of the max-of-20 rule: {[(round(float((good>t).mean()),2), round(float((bad>t).mean()),2)) for t in np.percentile(sub20,[5,50,95])]}")

# POT / GPD
u = np.percentile(oof, 90); exc = oof[oof > u] - u; c, _, s = genpareto.fit(exc, floc=0); pexc = 0.005 / 0.10; t_pot = u + genpareto.ppf(1 - pexc, c, 0, s)
rules = {"R0 val max of 20 (current)": float(vs300.max()), "R1 OOF 95th pct": np.percentile(oof, 95), "R2 OOF 99th pct": np.percentile(oof, 99), "R3 OOF max of 320": oof.max(),
         "R4 OOF mean+3sd": oof.mean() + 3 * oof.std(), "R5 POT/GPD 0.5%": t_pot, "ORACLE (test-optimal, p=5%)": t_or}

# R7 subtle synthetic defects (generated ONCE from the 20 val images, fixed parameters)
pc = load_model("results/models/screw_L2_256.pt", log=lambda *a: None); syn_imgs, g = [], np.random.default_rng(7)
for im in tr[val_i]:
    obj, _ = segment(im); ys, xs = np.where(cv2.erode(obj, np.ones((7, 7), np.uint8)))
    for k in range(10):
        x = im.copy().astype(np.float32); area = g.uniform(60, 260); j = g.integers(len(ys)); cy, cx = ys[j], xs[j]; delta = g.choice([-1, 1]) * g.uniform(20, 45)
        layer = np.zeros(im.shape[:2], np.float32)
        if k % 2 == 0: r = np.sqrt(area / np.pi); cv2.circle(layer, (int(cx), int(cy)), max(2, int(r)), 1.0, -1)                         # dent / blob
        else: ang = g.uniform(0, np.pi); L = area / 2.5; p1 = (int(cx + L / 2 * np.cos(ang)), int(cy + L / 2 * np.sin(ang))); p0 = (int(cx - L / 2 * np.cos(ang)), int(cy - L / 2 * np.sin(ang))); cv2.line(layer, p0, p1, 1.0, 2)   # thin scratch
        layer = cv2.GaussianBlur(layer, (0, 0), 1.0) * (obj > 0); x += delta * layer[..., None]; syn_imgs.append(np.clip(x, 0, 255).astype(np.uint8))
syn = pc.score(np.stack(syn_imgs))[1]; from sklearn.metrics import roc_auc_score
a_syn = roc_auc_score(np.r_[np.zeros(len(oof)), np.ones(len(syn))], np.r_[oof, syn]); a_real = E.image_auroc(lab, sc)
print(f"H20 synthetic (n={len(syn)}): median {np.median(syn):.3f} (real defects {np.median(bad):.3f}); AUROC vs OOF good {a_syn:.3f} (real test {a_real:.3f})")
grid_cost_syn = np.array([PMAIN * CFN * (syn <= t).mean() + (1 - PMAIN) * CFP * (oof > t).mean() for t in ts]); rules["R7 subtle synthetic (p=5%)"] = float(ts[np.argmin(grid_cost_syn)])

print(f"\n{'rule':32s}{'thr':>7s}{'test FPR':>10s}{'recall':>8s}" + "".join(f"{'cost p='+str(p):>13s}" for p in PS)); res = {}
for n, t in rules.items(): r = at(t); res[n] = r; print(f"{n:32s}{r['thr']:7.3f}{r['fpr']:10.3f}{r['recall']:8.3f}" + "".join(f"{r[f'cost_p{p}']:13.3f}" for p in PS))
print(f"(scale for p=5%: accept everything {PMAIN*CFN:.2f}, reject everything {1-PMAIN:.2f})")

# R6: k real defects, 200 random draws; evaluated on the remaining defects + test good
print("\nR6 k real defects (200 draws): threshold minimising cost at p=5% on {320 OOF good + k real defects}")
for k in (5, 10, 20):
    out = []
    for _ in range(200):
        pick = rng.choice(len(bad), k, replace=False); rest = np.delete(bad, pick); cal = bad[pick]
        cg = np.array([PMAIN * CFN * (cal <= t).mean() + (1 - PMAIN) * CFP * (oof > t).mean() for t in ts]); t = ts[np.argmin(cg)]
        fpr, rec = float((good > t).mean()), float((rest > t).mean()); out.append((t, fpr, rec, *[cost(fpr, rec, p) for p in PS]))
    o = np.array(out); orc = [cost(res["ORACLE (test-optimal, p=5%)"]["fpr"], res["ORACLE (test-optimal, p=5%)"]["recall"], p) for p in PS]
    res[f"R6 k={k} real defects"] = dict(thr_mean=float(o[:, 0].mean()), thr_sd=float(o[:, 0].std()), fpr=float(o[:, 1].mean()), recall=float(o[:, 2].mean()), **{f"cost_p{p}": float(o[:, 3 + i].mean()) for i, p in enumerate(PS)}, **{f"cost_p{p}_sd": float(o[:, 3 + i].std()) for i, p in enumerate(PS)})
    print(f"  k={k:2d}: thr {o[:,0].mean():.3f} +/- {o[:,0].std():.3f} | FPR {o[:,1].mean():.3f} recall {o[:,2].mean():.3f} | cost p=5% {o[:,4].mean():.3f} +/- {o[:,4].std():.3f} (oracle {orc[1]:.3f}) | p=1% {o[:,3].mean():.3f} | p=20% {o[:,5].mean():.3f}")
json.dump(dict(rules=res, h17=dict(sub20_sd=float(sub20.std()), q99_sd=float(q99.std()), max320_sd=float(mx.std())), h20=dict(syn_median=float(np.median(syn)), auroc=float(a_syn)), h21=dict(mean_diff=float(d21.mean()))), open("results/m11_rules.json", "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8)); b = np.linspace(0.8, 2.0, 60)
for d, c, l in [(oof, "#2a6fbb", "OOF good (320)"), (good, "#3a8f5c", "test good (41)"), (bad, "#c05a2b", "test defective (119)"), (syn, "#888", "subtle synthetic (200)")]: ax[0].hist(d, bins=b, alpha=.5, color=c, label=l, density=True)
for n, t in rules.items():
    if n[:2] in ("R0", "R2", "OR"): ax[0].axvline(t, ls="--" if "OR" not in n else ":", color={"R0": "#2a6fbb", "R2": "#222", "OR": "#c00"}[n[:2]], lw=1.2, label=n)
ax[0].legend(fontsize=7); ax[0].set_title("score distributions (fast config)"); ax[0].set_xlabel("image score")
ax[1].hist(sub20, bins=40, color="#2a6fbb", alpha=.6, label="max of 20 random OOF good images"); ax[1].hist(mx, bins=40, color="#222", alpha=.6, label="max of 320 (bootstrap)"); ax[1].legend(fontsize=7); ax[1].set_title("how much the threshold moves with the calibration sample"); ax[1].set_xlabel("threshold")
ax[2].plot(ts, cost_grid, color="#222", label="test cost, p=5% (oracle curve)")
for n, t in rules.items(): ax[2].plot(t, res[n]["cost_p0.05"], "o", label=n[:28])
ax[2].set_yscale("log"); ax[2].set_xlim(0.9, 1.6); ax[2].legend(fontsize=6); ax[2].set_title("expected cost per part (miss=20x false alarm), p=5%"); ax[2].set_xlabel("threshold")
plt.tight_layout(); plt.savefig("results/m11_threshold.png", dpi=62); print("wrote results/m11_threshold.png")
