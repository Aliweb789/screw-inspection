# %% [markdown]
# # Milestone 1: understanding MVTec `screw`
# Run after extracting to data/mvtec_screw/screw/
# %%
import sys; sys.path.insert(0, "..")
from collections import Counter
import numpy as np, matplotlib.pyplot as plt
from src.data import list_split, load_image, load_mask
ROOT = "../data/mvtec_screw/screw"
train, test = list_split(ROOT, "train"), list_split(ROOT, "test")
print("train:", Counter(t for _, t, _ in train)); print("test:", Counter(t for _, t, _ in test))
# %%
im = load_image(train[0][0]); print(im.shape, im.dtype, im.mean(), im.std())
# %% good vs defective with mask overlay
types = sorted({t for _, t, _ in test if t != "good"})
fig, ax = plt.subplots(3, len(types) + 1, figsize=(3 * (len(types) + 1), 9))
g = [x for x in test if x[1] == "good"][0]
ax[0, 0].imshow(load_image(g[0]), cmap="gray"); ax[0, 0].set_title("good")
for j, t in enumerate(types, 1):
    p, _, m = [x for x in test if x[1] == t][0]; im = load_image(p); mk = load_mask(m, im.shape)
    ax[0, j].imshow(im); ax[0, j].set_title(t); ax[1, j].imshow(mk, cmap="gray")
    ov = im.copy(); ov[mk] = (0.5 * ov[mk] + [127, 0, 0]).astype(np.uint8); ax[2, j].imshow(ov)
    print(t, "defect area %.3f%% of image" % (100 * mk.mean()))
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
