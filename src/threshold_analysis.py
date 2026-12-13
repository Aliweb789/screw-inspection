"""M6 operating threshold with a cost argument. Needs results/models/screw_L2_256.pt and results/m6_clean_test.npz.
Cost model: a missed defect costs C_FN=20, a false alarm costs C_FP=1.  Expected cost per part at defect prevalence p:
    cost(t) = p * 20 * FNR(t) + (1 - p) * 1 * FPR(t)
The MVTec test set is 74% defective, which is NOT a production prevalence, so FNR and FPR are measured separately
(on defective / on good test images) and combined with an ASSUMED p. Precision at prevalence p = TPR p / (TPR p + FPR (1-p)).
Deployable rules may use ONLY held-out good images (+ synthetic defects made from them). The test oracle is a reference only."""
import sys, json
from pathlib import Path
import numpy as np, cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data
from src.patchcore import load_model

C_FN, C_FP = 20.0, 1.0; P_MAIN = 0.05; PS = (0.01, 0.05, 0.20)
ROOT = "data/mvtec_screw/screw"; rng = np.random.default_rng(0)
tr, _, _, _, _ = data.load_arrays(ROOT, "train", 256, Path(ROOT).parent / "cache"); _, val_i = data.split_train_val(len(tr), 20, 0); val = tr[val_i]
z = np.load("results/m6_clean_test.npz"); sc, lab, vs = z["scores"], z["labels"], z["val_scores"]
good, bad = sc[lab == 0], sc[lab == 1]

def synth(im):
    """Synthetic defects from a GOOD image only: CutPaste-style patch + thin dark/bright scratch lines (no real defect used)."""
    out = []
    for k in range(10):
        x = im.copy(); H, W = x.shape[:2]
        if k % 2 == 0:                                            # cut a patch from one place, paste elsewhere (jittered brightness)
            s = int(rng.integers(14, 36)); y0, x0 = rng.integers(0, H - s, 2); y1, x1 = rng.integers(0, H - s, 2)
            x[y1:y1 + s, x1:x1 + s] = np.clip(im[y0:y0 + s, x0:x0 + s].astype(np.float32) * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
        else:                                                     # scratch: short thin line
            p0 = rng.integers(40, 216, 2); ang = rng.uniform(0, np.pi); L = int(rng.integers(15, 45))
            p1 = (p0 + L * np.array([np.cos(ang), np.sin(ang)])).astype(int); col = int(rng.choice([40, 230]))
            cv2.line(x, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (col,) * 3, int(rng.integers(1, 3)))
        out.append(x)
    return out
pc = load_model("results/models/screw_L2_256.pt")
syn_imgs = np.stack([s for im in val for s in synth(im)]); _, syn = pc.score(syn_imgs)
print(f"scores: val-good (n=20) median {np.median(vs):.3f} max {vs.max():.3f} | test-good (41) median {np.median(good):.3f} max {good.max():.3f} | "
      f"test-defect (119) median {np.median(bad):.3f} | synthetic defects (200) median {np.median(syn):.3f}")
from sklearn.metrics import roc_auc_score
print(f"AUROC separating synthetic defects from val-good: {roc_auc_score(np.r_[np.zeros(20), np.ones(200)], np.r_[vs, syn]):.3f}  (real test: {roc_auc_score(lab, sc):.3f})")

ts = np.linspace(min(sc.min(), syn.min()) * 0.98, max(sc.max(), syn.max()) * 1.02, 600)
fpr = lambda g, t: (g[None, :] > t[:, None]).mean(1); fnr = lambda b, t: (b[None, :] <= t[:, None]).mean(1)
cost = lambda g, b, p: p * C_FN * fnr(b, ts) + (1 - p) * C_FP * fpr(g, ts)
def at(t): return dict(thr=float(t), fpr=float((good > t).mean()), recall=float((bad > t).mean()), **{f"cost_p{p}": float(p * C_FN * (bad <= t).mean() + (1 - p) * C_FP * (good > t).mean()) for p in PS})
rules = {"val max (current)": vs.max(), "val 2nd-largest": np.sort(vs)[-2], "val mean + 3 sd": vs.mean() + 3 * vs.std(),
         "synthetic-optimal (p=5%)": ts[np.argmin(P_MAIN * C_FN * fnr(syn, ts) + (1 - P_MAIN) * C_FP * fpr(vs, ts))],
         "ORACLE on test (not deployable)": ts[np.argmin(cost(good, bad, P_MAIN))]}
print(f"\n{'rule':34s}{'thr':>7s}{'FPR':>7s}{'recall':>8s}" + "".join(f"{'cost p='+str(p):>13s}" for p in PS))
res = {}
for n, t in rules.items():
    r = at(t); res[n] = r; print(f"{n:34s}{r['thr']:7.3f}{r['fpr']:7.3f}{r['recall']:8.3f}" + "".join(f"{r[f'cost_p{p}']:13.3f}" for p in PS))
print(f"(for scale: 'never inspect, accept everything' costs p*{C_FN:.0f} = " + ", ".join(f"{p*C_FN:.2f} at p={p}" for p in PS) + "; 'reject everything' costs 1-p = " + ", ".join(f"{1-p:.2f}" for p in PS) + ")")
json.dump(res, open("results/m6_threshold_rules.json", "w"), indent=1)

# precision/recall at prevalence P_MAIN for the chosen rules
t0 = rules["synthetic-optimal (p=5%)"]; r = at(t0); prec = r["recall"] * P_MAIN / (r["recall"] * P_MAIN + r["fpr"] * (1 - P_MAIN) + 1e-12)
print(f"\nAt prevalence {P_MAIN:.0%} with the synthetic-optimal threshold: recall {r['recall']:.2f}, FPR {r['fpr']:.2f} -> precision {prec:.2f} (about {100*(1-prec):.0f}% of rejected parts would be false alarms)")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
b = np.linspace(ts.min(), ts.max(), 45)
for d, c, l in [(vs, "#2a6fbb", "val good (20)"), (good, "#3a8f5c", "test good (41)"), (bad, "#c05a2b", "test defective (119)"), (syn, "#888", "synthetic defects (200)")]:
    ax[0].hist(d, bins=b, alpha=.5, color=c, label=l, density=True)
for n, t in rules.items(): ax[0].axvline(t, ls="--" if "ORACLE" not in n else ":", lw=1.2, label=n if n in ("val max (current)", "synthetic-optimal (p=5%)", "ORACLE on test (not deployable)") else None, color={"val max (current)": "#2a6fbb", "synthetic-optimal (p=5%)": "#222", "ORACLE on test (not deployable)": "#c00"}.get(n, "#bbb"))
ax[0].set_title("Score distributions and thresholds"); ax[0].set_xlabel("image anomaly score (max of map)"); ax[0].legend(fontsize=7)
for p, c in zip(PS, ("#3a8f5c", "#222", "#c05a2b")):
    ax[1].plot(ts, cost(good, bad, p), color=c, label=f"p={p:.0%}"); ax[1].plot(ts[np.argmin(cost(good, bad, p))], cost(good, bad, p).min(), "o", color=c)
ax[1].axvline(rules["val max (current)"], color="#2a6fbb", ls="--", lw=1); ax[1].set_yscale("log"); ax[1].set_title("Expected cost per part (FN=20x FP), test-measured"); ax[1].set_xlabel("threshold"); ax[1].legend(fontsize=8)
rec = 1 - fnr(bad, ts); fp_ = fpr(good, ts)
for p, c in zip(PS, ("#3a8f5c", "#222", "#c05a2b")):
    pr = rec * p / (rec * p + fp_ * (1 - p) + 1e-12); ax[2].plot(rec, pr, color=c, label=f"prevalence {p:.0%}")
ax[2].set_xlabel("recall (defects caught)"); ax[2].set_ylabel("precision (rejected parts that are truly defective)"); ax[2].set_title("Precision/recall trade-off"); ax[2].legend(fontsize=8); ax[2].set_ylim(0, 1.02)
plt.tight_layout(); plt.savefig("results/m6_threshold.png", dpi=65); print("wrote results/m6_threshold.png")
