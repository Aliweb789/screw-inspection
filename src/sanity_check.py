"""Sanity-check a photo dataset BEFORE any model sees it.

    python src/sanity_check.py [--root data/my_screws] [--log data/my_screws/log.csv]
    python src/sanity_check.py --selftest        # run on synthetic photos with planted faults

Layout: <root>/train/good, <root>/test/good, <root>/test/<defect_type>/ (images: jpg/jpeg/png).
Per-image checks (reference = train/good, using robust median/MAD so a few bad photos do not hide themselves):
  BLUR, OVEREXPOSED, UNDEREXPOSED, BRIGHTNESS_SHIFT, MISFRAMED, SIZE_MISMATCH, NOT_EMPTY (for `missing`).
Dataset-level checks:
  LEAK     same file name / identical bytes / near-duplicate picture in train and test       (error)
           (near-duplicate = clearly closer to a train image than two genuine train shots are to each other:
            catches copies and quality>=~80 re-saves, NOT heavily re-compressed copies or a different shot of the same placement)
  CSV      log.csv rows without files, files without rows, a screw_id in both train and test (error)
  CUE      a trivial statistic (background brightness, sharpness, capture order from EXIF/`shot_order`) separates
           good from defective test images, or train-good from test-good (warning): the MVTec `screw` trap.
Exit code 1 if any error. Writes results/my_screws_sanity.csv (one row per image).
"""
import argparse, csv, hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np, cv2
from sklearn.metrics import roc_auc_score

EXT = {".jpg", ".jpeg", ".png"}


def list_images(root):
    root = Path(root); out = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in EXT and not p.name.startswith("."):
            rel = p.relative_to(root).parts
            if len(rel) == 3 and rel[0] in ("train", "test"):
                out.append((p, rel[0], rel[1]))
    return out


def exif_time(path):
    """Capture time (epoch seconds) from EXIF DateTimeOriginal, or nan if the file has none."""
    try:
        from PIL import Image; import datetime as dt
        ex = Image.open(path).getexif().get_ifd(0x8769)          # Exif sub-IFD
        v = ex.get(36867) or Image.open(path).getexif().get(306)  # DateTimeOriginal, else DateTime
        return dt.datetime.strptime(v, "%Y:%m:%d %H:%M:%S").timestamp() if v else float("nan")
    except Exception:
        return float("nan")


def crop_img(im, crop):
    if crop is None: return im
    x, y, w, h = crop
    return im[y:y + h, x:x + w]


def analyse(path, max_side=512, crop=None):
    im = cv2.imread(str(path))                          # applies EXIF orientation
    if im is None: return None
    oh, ow = im.shape[:2]
    if crop is not None and (crop[0] < 0 or crop[1] < 0 or crop[0] + crop[2] > ow or crop[1] + crop[3] > oh):
        return dict(bad_crop=True, w=ow, h=oh)
    im = crop_img(im, crop)
    h, w = im.shape[:2]; s = max_side / max(h, w)
    g = cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bg = float(np.median(g))                            # assumes paper fills > half the frame
    m = cv2.morphologyEx((np.abs(g.astype(np.int16) - bg) > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # object differs from background in EITHER direction (dark-on-light or light-on-dark)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); x, y, bw, bh, a = st[k]
        gh, gw = g.shape
        area, cx, cy = a / g.size, cen[k][0] / gw, cen[k][1] / gh
        border = bool(x <= 2 or y <= 2 or x + bw >= gw - 2 or y + bh >= gh - 2)
    else:
        area, cx, cy, border = 0.0, np.nan, np.nan, False
    thumb = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return dict(w=ow, h=oh, bg=bg, sharp=float(cv2.Laplacian(g, cv2.CV_64F).var()), area=area, cx=cx, cy=cy,
                border=border, t=exif_time(path), md5=hashlib.md5(Path(path).read_bytes()).hexdigest(), thumb=thumb)


def mad_sd(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else 0.0


def number_in(name):
    d = "".join(c if c.isdigit() else " " for c in name).split()
    return int(d[-1]) if d else -1


def main(root, log_csv, out_csv, crop=None):
    rows = []
    for p, split, typ in list_images(root):
        r = analyse(p, crop=crop) or {}
        rows.append(dict(path=p, name=p.name, stem=p.stem, split=split, type=typ, flags=[], **r))
    errors, warns = [], []
    bad = [r for r in rows if "bg" not in r]
    for r in bad: errors.append(f"{'CROP outside image' if r.get('bad_crop') else 'UNREADABLE'} {r['path']} ({r.get('w')}x{r.get('h')})")
    rows = [r for r in rows if "bg" in r]
    ref = [r for r in rows if r["split"] == "train" and r["type"] == "good"]
    if len(ref) < 10: errors.append(f"only {len(ref)} train/good images (need ~100 for a meaningful reference)")
    if not ref: return report(rows, errors, warns, out_csv)
    med = lambda k: float(np.nanmedian([r[k] for r in ref]))
    sd = lambda k: mad_sd([r[k] for r in ref])
    size_mode = max(set((r["w"], r["h"]) for r in ref), key=[(r["w"], r["h"]) for r in ref].count)
    ref_bg, ref_sharp, ref_area = med("bg"), med("sharp"), med("area")
    bg_tol = max(10.0, 4 * sd("bg")); pos_tol = max(0.05, 4 * max(sd("cx"), sd("cy")))
    for r in rows:
        f = r["flags"]
        if r["type"] != "missing" and r["sharp"] < 0.5 * ref_sharp: f.append("BLUR")   # empty frame has no edges
        if r["bg"] > 245: f.append("OVEREXPOSED")
        if r["bg"] < 90: f.append("UNDEREXPOSED")
        if abs(r["bg"] - ref_bg) > bg_tol: f.append("BRIGHTNESS_SHIFT")
        if (r["w"], r["h"]) != size_mode: f.append("SIZE_MISMATCH")
        if r["type"] == "missing":
            if r["area"] > 0.2 * ref_area: f.append("NOT_EMPTY")
        else:
            off = np.hypot(r["cx"] - med("cx"), r["cy"] - med("cy")) if r["area"] > 0 else 9
            good = r["type"] == "good"; k = 1 if good else 2.5      # defects may legitimately move area/centroid
            if r["border"] or off > k * pos_tol or not (ref_area / (1.6 * k) <= r["area"] <= 1.6 * k * ref_area): f.append("MISFRAMED")

    # ---- leakage between train and test
    tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    tr_names = {r["stem"] for r in tr}; tr_md5 = {r["md5"]: r for r in tr}
    for r in te:
        if r["stem"] in tr_names: errors.append(f"LEAK same file name in train and test: {r['name']}")
        if r["md5"] in tr_md5: errors.append(f"LEAK identical bytes: test/{r['type']}/{r['name']} == train/{tr_md5[r['md5']]['name']}")
    if len(tr) >= 5:                                   # near-duplicates (re-saved / lightly edited copies)
        T = np.stack([t["thumb"].ravel() for t in tr])
        mad = lambda a, B: np.abs(B - a).mean(1)
        nn = [np.sort(mad(T[i], T))[1] for i in range(len(T))]   # nearest OTHER train image (skip itself)
        base = float(np.median(nn))                              # how similar two genuinely different shots are
        for r in te:
            d = mad(r["thumb"].ravel(), T); j = int(np.argmin(d))
            if r["md5"] != tr[j]["md5"] and d[j] < 0.5 * base:
                errors.append(f"LEAK near-duplicate: test/{r['type']}/{r['name']} ~ train/{tr[j]['name']} "
                              f"(diff {d[j]:.2f} vs typical {base:.2f} between different train shots)")

    # ---- CSV log consistency
    if log_csv and Path(log_csv).exists():
        L = list(csv.DictReader(open(log_csv)))
        if L:
            logged = {x["filename"] for x in L}; files = {r["name"] for r in rows}
            for n in sorted(logged - files): errors.append(f"CSV row without file: {n}")
            for n in sorted(files - logged): errors.append(f"CSV missing row for file: {n}")
            tr_s = {x["screw_id"] for x in L if x["split"] == "train" and x["screw_id"]}
            te_s = {x["screw_id"] for x in L if x["split"] == "test" and x["screw_id"]}
            if tr_s & te_s: errors.append(f"LEAK screw_id in both train and test: {sorted(tr_s & te_s)[:5]}")
            by_file = {x["filename"]: x for x in L}
            for r in rows:
                x = by_file.get(r["name"])
                if x and (x["split"] != r["split"] or x["defect_type"] != r["type"]):
                    errors.append(f"CSV says {x['split']}/{x['defect_type']} but file is in {r['split']}/{r['type']}: {r['name']}")
            if all((x.get("shot_order") or "").strip().lstrip("-").isdigit() for x in L):   # optional CSV column
                for r in rows:
                    if r["name"] in by_file: r["t"] = float(by_file[r["name"]]["shot_order"])
            sessions = {x["session"] for x in L}
            if len(sessions) > 1: warns.append(f"{len(sessions)} sessions logged {sorted(sessions)}: check brightness drift between them")
        else:
            warns.append("log.csv has no rows")

    # ---- trivial cues (what a model could learn instead of the defect)
    def cue(a, b, title):
        if len(a) < 5 or len(b) < 5: return
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        for k in ["bg", "sharp", "area", "cx", "cy"]:
            v = np.array([r[k] for r in a + b], float)
            if np.isnan(v).any(): continue
            auc = roc_auc_score(y, v)
            if max(auc, 1 - auc) >= 0.80:
                msg = (f"{title}: '{k}' alone separates them with AUROC {max(auc, 1 - auc):.2f} "
                       f"(mean {np.mean([r[k] for r in a]):.3g} vs {np.mean([r[k] for r in b]):.3g})")
                # brightness/sharpness can never be a real defect signal -> warning; screw area/position can be
                # the defect itself (bent, missing head) -> information only, but check it is not a framing habit
                warns.append(("CUE " if k in ("bg", "sharp") else "INFO geometry ") + msg)
        t = np.array([r.get("t", np.nan) for r in a + b], float)       # capture time / shot order (EXIF or CSV)
        if not np.isnan(t).any() and len(set(t)) > 1:
            auc = roc_auc_score(y, t)
            if max(auc, 1 - auc) >= 0.80:
                warns.append(f"CUE {title}: capture order alone gives AUROC {max(auc, 1 - auc):.2f} (one class was shot earlier/later: shuffle shooting order)")
    if all(np.isnan(r.get("t", np.nan)) for r in rows):
        warns.append("INFO no capture times (no EXIF, no shot_order column in log.csv): shooting-order cue could not be checked")
    tg = [r for r in te if r["type"] == "good"]; trg = ref
    cue(trg, tg, "train/good vs test/good (lighting/session drift)")
    for t in sorted({r["type"] for r in te} - {"good", "missing"}):
        cue(tg, [r for r in te if r["type"] == t], f"test/good vs test/{t}")
    return report(rows, errors, warns, out_csv)


def report(rows, errors, warns, out_csv):
    print(f"{len(rows)} images")
    groups = {}
    for r in rows: groups.setdefault((r["split"], r["type"]), []).append(r)
    print(f"{'group':26s}{'n':>4s}{'bg':>7s}{'sharp':>8s}{'area%':>7s}  flagged")
    for (s, t), g in sorted(groups.items()):
        fl = sum(bool(r["flags"]) for r in g)
        print(f"{s + '/' + t:26s}{len(g):4d}{np.mean([r['bg'] for r in g]):7.1f}{np.mean([r['sharp'] for r in g]):8.1f}"
              f"{100 * np.mean([r['area'] for r in g]):7.2f}  {fl}")
    for r in rows:
        if r["flags"]: print(f"  FLAG {r['split']}/{r['type']}/{r['name']}: {','.join(r['flags'])}")
    for w in warns: print("INFO " if w.startswith("INFO") else "WARN ", w.removeprefix("INFO "))
    for e in errors: print("ERROR", e)
    warns = [w for w in warns if not w.startswith("INFO")]
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["split", "type", "name", "bg", "sharp", "area", "cx", "cy", "flags"])
            for r in rows: wr.writerow([r["split"], r["type"], r["name"], f"{r['bg']:.1f}", f"{r['sharp']:.1f}", f"{r['area']:.4f}",
                                        f"{r['cx']:.3f}", f"{r['cy']:.3f}", " ".join(r["flags"])])
    print(f"=> {len(errors)} errors, {len(warns)} warnings")
    return errors, warns, rows


def preview(root, crop, n=6):
    """Montage of sample photos with the crop rectangle drawn, to check by eye that the screw fits in the window."""
    imgs = list_images(root); rng = np.random.default_rng(0)
    pick = [imgs[i] for i in rng.permutation(len(imgs))[:n]]
    tiles = []
    for p, sp, t in pick:
        im = cv2.imread(str(p))
        if crop: x, y, w, h = crop; cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 255), max(2, im.shape[1] // 200))
        s = 400 / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s)
        canvas = np.full((400, 400, 3), 255, np.uint8); canvas[:im.shape[0], :im.shape[1]] = im; tiles.append(canvas)
    if tiles:
        while len(tiles) % 3: tiles.append(np.full((400, 400, 3), 255, np.uint8))
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        Path("results").mkdir(exist_ok=True); cv2.imwrite("results/crop_preview.png", np.vstack(rows)); print("wrote results/crop_preview.png")


def selftest():
    """Synthetic photos: paper + dark 'screw', with planted faults the script must catch (and clean data it must not)."""
    rng = np.random.default_rng(0); tmp = Path(tempfile.mkdtemp(prefix="sanity_selftest_"))

    def photo(path, bg=200, dx=0, dy=0, blur=0, bent=False, empty=False):
        im = np.full((600, 800), bg, np.uint8)
        im = (im + rng.normal(0, 2, im.shape)).clip(0, 255).astype(np.uint8)
        if not empty:
            cx, cy = 400 + dx, 300 + dy; cv2.rectangle(im, (cx - 120, cy - 12), (cx + 120, cy + 12), 60, -1)
            cv2.circle(im, (cx - 120, cy), 30, 50, -1)
            if bent: cv2.line(im, (cx + 120, cy), (cx + 170, cy + 60), 60, 22)
        if blur: im = cv2.GaussianBlur(im, (0, 0), blur)
        path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))

    j = lambda: dict(dx=int(rng.integers(-6, 7)), dy=int(rng.integers(-6, 7)))
    for i in range(40): photo(tmp / f"train/good/train_good_s1_{i:03d}.jpg", bg=200 + rng.integers(-2, 3), **j())
    for i in range(10): photo(tmp / f"test/good/test_good_s1_{i:03d}.jpg", bg=200 + rng.integers(-2, 3), **j())
    for i in range(8): photo(tmp / f"test/bent/test_bent_s1_{i:03d}.jpg", bent=True, **j())
    for i in range(8): photo(tmp / f"test/rusted/test_rusted_s1_{i:03d}.jpg", bg=170, **j())          # planted: darker (MVTec trap)
    for i in range(6): photo(tmp / f"test/missing/test_missing_s1_{i:03d}.jpg", empty=True)
    photo(tmp / "train/good/train_good_s1_900.jpg", blur=9, **j())                                    # planted: blurry
    photo(tmp / "train/good/train_good_s1_901.jpg", bg=252, **j())                                    # planted: overexposed
    photo(tmp / "train/good/train_good_s1_902.jpg", dx=330, dy=0)                                  # planted: misframed (at border)
    import shutil
    shutil.copy(tmp / "train/good/train_good_s1_003.jpg", tmp / "test/good/dup_of_train.jpg")        # planted: identical bytes
    cv2.imwrite(str(tmp / "test/good/resaved_of_train.jpg"), cv2.imread(str(tmp / "train/good/train_good_s1_010.jpg")),
                [cv2.IMWRITE_JPEG_QUALITY, 90])                                                      # planted: re-encoded copy
    photo(tmp / "test/good/train_good_s1_005.jpg", **j())                                            # planted: same name as a train file
    errors, warns, rows = main(tmp, None, None)
    flagged = {r["name"]: r["flags"] for r in rows}
    must = [("train_good_s1_900.jpg", "BLUR"), ("train_good_s1_901.jpg", "OVEREXPOSED"), ("train_good_s1_902.jpg", "MISFRAMED")]
    ok = all(f in flagged[n] for n, f in must)
    ok &= any("identical bytes" in e for e in errors) and any("same file name" in e for e in errors)
    ok &= any("near-duplicate" in e and "resaved_of_train" in e for e in errors)
    ok &= sum("near-duplicate" in e for e in errors) == 1                                          # no false near-dups
    ok &= any("test/good vs test/rusted" in w and "'bg'" in w for w in warns)
    clean = [n for n, f in flagged.items() if n.startswith("train_good_s1_0") and f]
    ok &= not clean and not any("test/good vs test/bent" in w for w in warns)
    # same planted faults must still be caught through a crop window (800x600 images, crop around the screw)
    print("\n--- again with crop (100,50,600,500)")
    _, _, rows2 = main(tmp, None, None, crop=(100, 50, 600, 500)); fl2 = {r["name"]: r["flags"] for r in rows2}
    ok &= all(f in fl2.get(n, []) for n, f in must)
    ok &= not [n for n, f in fl2.items() if n.startswith("train_good_s1_0") and f]
    errs3, _, _ = main(tmp, None, None, crop=(500, 400, 600, 500))                              # crop outside the 800x600 image
    ok &= any("CROP outside image" in e for e in errs3)
    print("\nSELFTEST", "PASSED" if ok else f"FAILED (false flags on clean images: {clean})")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/my_screws"); ap.add_argument("--log", default="data/my_screws/log.csv")
    ap.add_argument("--out", default="results/my_screws_sanity.csv"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="fixed crop window in ORIGINAL pixels")
    ap.add_argument("--save-crop", action="store_true", help="write --crop to <root>/crop.json (used by the loader too)")
    ap.add_argument("--preview", action="store_true", help="save results/crop_preview.png with the crop drawn on sample photos")
    a = ap.parse_args()
    if a.selftest: sys.exit(selftest())
    cj = Path(a.root) / "crop.json"
    crop = tuple(a.crop) if a.crop else (tuple(json.load(open(cj))["crop"]) if cj.exists() else None)
    if a.save_crop and crop: json.dump({"crop": list(crop)}, open(cj, "w")); print("saved", cj)
    if a.preview: preview(a.root, crop)
    print("crop:", crop)
    errors, _, _ = main(a.root, a.log, a.out, crop)
    sys.exit(1 if errors else 0)
