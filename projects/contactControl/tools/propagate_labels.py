"""Bir referans fotograftaki yaysiz isaretlerini ayni kalibin diger fotograflarina tasir.

Kullanim: python tools/propagate_labels.py "doc/3 kontak/yaysız" <referans.jpg> <kontrol_klasoru> [satir sutun]

Detektorler fotograflar arasinda yerinde dondurulmus olabilir; bu yuzden her yuva ayri eslenir:
  1) Hough ile 15 detektor bulunur, satir/sutun sirasina dizilir.
  2) Referanstaki her detektor kirpintisi, hedefteki ayni yuvadaki detektorle SIFT + RANSAC
     benzerlik donusumuyle (donme+olcek+oteleme) eslenir; o detektorun isaretleri tasinir.
Tum detektorleri bulunamayan (yakin cekim) fotograflar atlanir.
Sonuc: etiket_oneri.json ve kontrol klasorune numarali isaretli kucuk resimler.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import find_detectors  # noqa: E402

folder, ref, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
ROWS, COLS = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (5, 3)
N = ROWS * COLS
os.makedirs(outdir, exist_ok=True)
labels = json.load(open(os.path.join(folder, "etiket.json"), encoding="utf-8"))
files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
sift = cv2.SIFT_create()
bf = cv2.BFMatcher()
CW = 500  # detektor kirpinti boyu


def read(f):
    return cv2.imdecode(np.fromfile(os.path.join(folder, f), np.uint8), cv2.IMREAD_COLOR)


def grid(img):
    rims = find_detectors(img, ROWS, COLS, N)
    if len(rims) != N:
        return None
    rims.sort(key=lambda c: c[1])
    rows = [sorted(rims[i * COLS:(i + 1) * COLS], key=lambda c: c[0]) for i in range(ROWS)]
    return [c for r in rows for c in r]


def crop(img, c):
    x, y, r = c
    h = 1.2 * r
    k = CW / (2 * h)
    M = np.float32([[k, 0, CW / 2 - k * x], [0, k, CW / 2 - k * y]])
    g = cv2.cvtColor(cv2.warpAffine(img, M, (CW, CW)), cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, d = sift.detectAndCompute(g, None)
    return M, kp, d


def to_img(M, pts):  # kirpinti -> orijinal
    Mi = cv2.invertAffineTransform(M)
    return [Mi @ np.array([x, y, 1.0]) for x, y in pts]


rimg = read(ref)
rg = grid(rimg)
assert rg, "referansta detektorler bulunamadi"
marks = np.float32(labels[ref])
slot_of = [int(np.argmin([np.hypot(mx - x, my - y) for x, y, _ in rg])) for mx, my in marks]
refc = [crop(rimg, c) for c in rg]

result, report = {}, []
for f in files:
    im = read(f)
    g = rg if f == ref else grid(im)
    if g is None:
        report.append(f"{f}: ATLANDI (yakin cekim / {N} detektor bulunamadi)")
        print(report[-1], flush=True)
        continue
    pts, weak = [], []
    for s in range(N):
        mine = [m for m, so in zip(marks, slot_of) if so == s]
        if not mine:
            continue
        if f == ref:
            pts += [list(map(float, m)) for m in mine]
            continue
        Mr, kr, dr = refc[s]
        Mt, kt, dt = crop(im, g[s])
        good = [m for m, n in bf.knnMatch(dr, dt, k=2) if m.distance < 0.8 * n.distance]
        A, inl = None, 0
        if len(good) >= 6:
            src = np.float32([kr[m.queryIdx].pt for m in good])
            dst = np.float32([kt[m.trainIdx].pt for m in good])
            A, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
            inl = int(mask.sum()) if mask is not None else 0
        if A is None or inl < 10:
            weak.append(s + 1)
            continue
        rc = [Mr @ np.array([x, y, 1.0]) for x, y in mine]           # ref orijinal -> ref kirpinti
        tc = [A @ np.array([x, y, 1.0]) for x, y in rc]               # ref kirpinti -> hedef kirpinti
        pts += [list(map(float, p)) for p in to_img(Mt, tc)]          # hedef kirpinti -> hedef orijinal
    result[f] = [[int(round(x)), int(round(y))] for x, y in pts]
    report.append(f"{f}: {len(pts)} isaret" + (f", ESLENEMEYEN yuva: {weak}" if weak else ""))
    print(report[-1], flush=True)
    s_ = 1000 / im.shape[0]
    v = cv2.resize(im, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA)
    for n, (x, y, r) in enumerate(g, 1):
        cv2.putText(v, str(n), (int(x * s_) - 8, int(y * s_) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for x, y in result[f]:
        cv2.circle(v, (int(x * s_), int(y * s_)), 14, (0, 0, 255), 3)
    cv2.putText(v, f, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(outdir, f), v)

json.dump(result, open(os.path.join(folder, "etiket_oneri.json"), "w", encoding="utf-8"), indent=1)
open(os.path.join(outdir, "rapor.txt"), "w", encoding="utf-8").write("\n".join(report))
