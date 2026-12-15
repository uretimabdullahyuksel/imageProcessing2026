"""Roboflow elle cizilmis kutulardan (teknim_kontak_yay) detektor ve siniflandirici veri setleri uretir."""
import glob, os, csv, collections, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import *
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"
RF = "D:/git/imageProcessing/projects/teknim_kontak_yay"
NAMES = ["konnektor", "yayli", "yaysiz"]
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
RED = 2

def load_jobs():
    orig = {}
    for d in ["kontak_yaylı", "kontak_yaysız"]:
        for f in glob.glob(f"{DESK}/{d}/*.jpg"): orig[os.path.splitext(os.path.basename(f))[0]] = f
    lab = {}
    for f in sorted(glob.glob(RF + "/*/labels/*.txt")):
        k = os.path.basename(f).split("_jpg")[0]
        if k not in lab: lab[k] = f
    return [(k, orig[k], lab[k]) for k in sorted(lab) if k in orig]

def rims_for(im, boxes):
    """Kalip ve tekli kiplerden, kontak kutularini en iyi kapsayan halka setini sec."""
    cands = []
    rmin, rmax = layout_radius(im.shape, 5, 3); cands.append(find_detectors(im, rmin, rmax, 15))
    m = min(im.shape[:2]); cands.append(find_detectors(im, m * 0.22, m * 0.62, 3))
    best, bs = [], -1
    for rims in cands:
        good = 0
        for (x, y, r) in rims:
            n = sum(1 for c, bx, by, bw, bh in boxes if c != 0 and np.hypot(bx - x, by - y) < 0.95 * r)
            good += (n == 4)
        if good > bs: best, bs = rims, good
    return best

def work(job):
    key, f, lf = job
    im = imread(f, RED); H, W = im.shape[:2]
    boxes = []
    for l in open(lf):
        if not l.strip(): continue
        c, x, y, w, h = map(float, l.split()[:5])
        boxes.append((int(c), x * W, y * H, w * W, h * H))
    rims = rims_for(im, boxes)
    det_out, cls_out = [], []
    for di, (x, y, r) in enumerate(rims):
        inside = [b for b in boxes if np.hypot(b[1] - x, b[2] - y) < 0.95 * r]
        contacts = [b for b in inside if b[0] != 0]
        for ci, (c, bx, by, bw, bh) in enumerate(contacts):
            crop = canonical_crop(im, (x, y), (bx, by), r)
            name = f"{key}_d{di:02d}_k{ci}.png"
            cv2.imwrite(f"{OUT}/cls_all/{NAMES[c]}/{name}", crop)
            cls_out.append(dict(file=f"{NAMES[c]}/{name}", image=key, det=di, label=NAMES[c], ang=round(np.degrees(np.arctan2(by - y, bx - x)), 1), r=round(r)))
        if len(contacts) == 4:
            sq, s, (x0, y0) = detector_square(im, (x, y, r))
            lines = []
            for c, bx, by, bw, bh in inside:
                cls = 1 if c == 0 else 0     # 0 = kontak, 1 = konnektor
                lines.append(f"{cls} {(bx - x0) * s / DET_SIZE:.5f} {(by - y0) * s / DET_SIZE:.5f} {bw * s / DET_SIZE:.5f} {bh * s / DET_SIZE:.5f}")
            name = f"{key}_d{di:02d}"
            cv2.imwrite(f"{OUT}/det_rf/all/images/{name}.jpg", sq, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(f"{OUT}/det_rf/all/labels/{name}.txt", "w").write("\n".join(lines) + "\n")
            det_out.append(name)
    return key, len(rims), len(det_out), cls_out

if __name__ == "__main__":
    for d in ["cls_all/yayli", "cls_all/yaysiz", "det_rf/all/images", "det_rf/all/labels"]: os.makedirs(f"{OUT}/{d}", exist_ok=True)
    jobs = load_jobs(); print("is", len(jobs))
    rows = []; ndet = 0
    with ProcessPoolExecutor(6) as ex:
        for key, nr, nd, co in ex.map(work, jobs):
            rows += co; ndet += nd
    with open(f"{OUT}/cls_all.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("detektor (4 kontakli):", ndet, "kontak kesiti:", len(rows), collections.Counter(r["label"] for r in rows))
