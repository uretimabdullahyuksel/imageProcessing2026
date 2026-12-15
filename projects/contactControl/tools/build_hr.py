"""Arastirma veri seti (hr): tam cozunurluklu 224 px kontak kesitleri + meta (kaynak, grup, etiket).
Kaynaklar: tray (Roboflow kutulari), tek (12.05 tekli dedektor, klasor etiketi), rig (1080p duzenek, resim basina 1 yaysiz)."""
import os, sys, glob, csv, math, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import imread, layout_radius, find_detectors as fd_common
from hires_crops import crop_full, hires
from pipeline import Inspector, ROOT
OUT = ROOT + "/dataset/hr"; SIZE, SPAN = 224, 0.55
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"

def save(name, crop): cv2.imwrite(f"{OUT}/img/{name}.png", crop); return f"img/{name}.png"

def job_tray(a):
    import build_from_rf as B
    key, f, lf = a
    im = imread(f, 1); H, W = im.shape[:2]
    boxes = []
    for l in open(lf):
        if not l.strip(): continue
        c, x, y, w, h = map(float, l.split()[:5]); boxes.append((int(c), x * W, y * H, w * W, h * H))
    small = imread(f, 2); sb = [(c, x / 2, y / 2, w / 2, h / 2) for c, x, y, w, h in boxes]
    rims = [(x * 2, y * 2, r * 2) for x, y, r in B.rims_for(small, sb)]
    rows = []
    for di, (x, y, r) in enumerate(rims):
        for ci, (c, bx, by, bw, bh) in enumerate([b for b in boxes if b[0] != 0 and math.hypot(b[1] - x, b[2] - y) < 0.95 * r]):
            n = f"tray_{key}_d{di:02d}_k{ci}"
            rows.append(dict(file=save(n, crop_full(im, (x, y), (bx, by), r, SIZE, SPAN)), src="tray", group=key, det=di,
                             label=int(c == 2), ang=round(math.degrees(math.atan2(by - y, bx - x)))))
    return rows

_ins = None
def job_auto(a):
    global _ins
    if _ins is None: _ins = Inspector()
    src, f, lab = a; im = imread(f)
    hs = hires(_ins, im, 1, 1, SIZE, SPAN)
    g = os.path.splitext(os.path.basename(f))[0]; rows = []
    if src == "rig":
        if len(hs) != 4: return rows
        order = np.argsort([-h["p"] for h in hs]); worst = order[0]
        for i, h in enumerate(hs):
            rows.append(dict(file=save(f"rig_{lab}_{g}_k{i}", h["crop"]), src="rig", group=f"{lab}_{g}", det=0,
                             label=int(i == worst), ang=-1, p0=round(h["p"], 3), margin=round(hs[worst]["p"] - hs[order[1]]["p"], 3)))
    else:
        for i, h in enumerate(hs):
            rows.append(dict(file=save(f"tek_{g}_k{i}", h["crop"]), src="tek", group=g, det=0, label=lab, ang=-1, p0=round(h["p"], 3)))
    return rows

if __name__ == "__main__":
    import build_from_rf as B
    os.makedirs(OUT + "/img", exist_ok=True)
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(job_tray, B.load_jobs()): rows += r
    print("tray", len(rows), flush=True)
    auto = [("tek", f, 0) for f in sorted(glob.glob(DESK + "/tek_kontak_yayli/dedektor/*.jpg"))] + \
           [("tek", f, 1) for f in sorted(glob.glob(DESK + "/tek_kontak_yaysiz/dedektor/*.jpg"))] + \
           [("rig", f, f"kontak{k}") for k in range(1, 5) for f in sorted(glob.glob(ROOT + f"/images/kontak{k}/*.jpg"))]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job_auto, auto): rows += r
    keys = ["file", "src", "group", "det", "label", "ang", "p0", "margin"]
    with open(OUT + "/meta.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    import collections; print(collections.Counter((r["src"], r["label"]) for r in rows))
