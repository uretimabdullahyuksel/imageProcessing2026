"""Kalite kapisindan gecen dedektorlerden YOLO 'kontak' tespit veri seti uretir -> ../dataset/det/"""
import os, glob, sys, cv2, numpy as np, random
from concurrent.futures import ProcessPoolExecutor
from common import *
from extract import SOURCES
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset", "det"))

def work(item):
    src, f, label, rows, cols, red = item
    if src == "duzenek": return []
    im = imread(f, red)
    dets = [d for d in inspect_image(im, rows, cols) if d["ok"]] if rows > 1 else []
    if len(dets) < 8:
        m = min(im.shape[:2]); dets = [d for d in inspect_image(im, 1, 3, m * 0.22, m * 0.62) if d["ok"]]
    out = []
    base_name = os.path.splitext(os.path.basename(f))[0]
    for di, d in enumerate(dets):
        b = d["base"]; p = polar(im, b)
        sq, s, (x0, y0) = detector_square(im, d["rim"])
        lines = []; okk = True
        for a, sc, c in d["contacts"]:
            pts = contact_polar_box(p, a * POLAR_W / 360, b)
            if pts is None or len(pts) < 50: okk = False; break
            q = (pts - [x0, y0]) * s
            x1, y1 = np.percentile(q, 0.5, axis=0); x2, y2 = np.percentile(q, 99.5, axis=0)
            w, h = x2 - x1, y2 - y1
            if not (25 < max(w, h) < 220 and min(w, h) > 12): okk = False; break
            lines.append(f"0 {(x1+x2)/2/DET_SIZE:.5f} {(y1+y2)/2/DET_SIZE:.5f} {w/DET_SIZE:.5f} {h/DET_SIZE:.5f}")
        if not okk: continue
        name = f"{src}_{base_name}_d{di:02d}"
        cv2.imwrite(f"{OUT}/all/images/{name}.jpg", sq, [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(f"{OUT}/all/labels/{name}.txt", "w").write("\n".join(lines) + "\n")
        out.append(name)
    return out

if __name__ == "__main__":
    os.makedirs(OUT + "/all/images", exist_ok=True); os.makedirs(OUT + "/all/labels", exist_ok=True)
    names = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(work, SOURCES, chunksize=2): names += r
    print("dedektor:", len(names))
