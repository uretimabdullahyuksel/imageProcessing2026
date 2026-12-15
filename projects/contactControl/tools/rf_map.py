"""Roboflow karolarini orijinal resimlerle eslestirir (yeniden boyut + olasi cevirme/dondurme)."""
import glob, os, sys, collections, cv2, numpy as np
from common import imread
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"
orig = {}
for d in ["kontak_yaylı", "kontak_yaysız"]:
    for f in glob.glob(f"{DESK}/{d}/*.jpg"): orig[os.path.splitext(os.path.basename(f))[0]] = f
root = sys.argv[1]
tiles = collections.defaultdict(list)
for f in glob.glob(root + "/*/images/*.jpg"):
    tiles[os.path.basename(f).split("_jpg")[0]].append(f)
print("kaynak", len(tiles), "orijinali olan", sum(k in orig for k in tiles))
TF = {"id": lambda a: a, "fh": lambda a: a[:, ::-1], "fv": lambda a: a[::-1], "r90": lambda a: np.rot90(a, 1), "r270": lambda a: np.rot90(a, 3), "r180": lambda a: a[::-1, ::-1]}
stats = collections.Counter()
for k in sorted(tiles)[:int(sys.argv[2])]:
    if k not in orig: continue
    o = cv2.cvtColor(imread(orig[k], 8), cv2.COLOR_BGR2GRAY)
    for t in tiles[k]:
        g = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (5, 5), 2)
        best = None
        for n, fn in TF.items():
            oo = np.ascontiguousarray(fn(o))
            r = cv2.resize(oo, g.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)
            r = cv2.GaussianBlur(r, (5, 5), 2)
            c = np.corrcoef(r.ravel(), g.ravel())[0, 1]
            if best is None or c > best[1]: best = (n, c)
        stats[best[0]] += 1
        print(os.path.basename(t)[:40], best[0], round(best[1], 3))
print(stats)
