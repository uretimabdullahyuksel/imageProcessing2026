"""Tum kaynaklardan kontak kesitlerini cikarir -> ../dataset/crops/<kaynak>/..png + ../dataset/crops.csv"""
import os, glob, csv, sys, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import *

DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"
RIG = "D:/git/imageProcessing/projects/contactControl/images"
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))

SOURCES = []  # (kaynak, dosya, etiket, satir, sutun, reduce)
for f in sorted(glob.glob(DESK + "/kontak_yaylı/*.jpg")): SOURCES.append(("tepsi_yayli", f, "yayli", 5, 3, 2))
for f in sorted(glob.glob(DESK + "/kontak_yaysız/*.jpg")): SOURCES.append(("tepsi_yaysiz", f, "yaysiz", 5, 3, 2))
for f in sorted(glob.glob(DESK + "/tek_kontak_yayli/dedektor/*.jpg")): SOURCES.append(("tek_yayli", f, "yayli", 1, 1, 4))
for f in sorted(glob.glob(DESK + "/tek_kontak_yaysiz/dedektor/*.jpg")): SOURCES.append(("tek_yaysiz", f, "yaysiz", 1, 1, 8))
for k in range(1, 5):
    for f in sorted(glob.glob(RIG + f"/kontak{k}/*.jpg")): SOURCES.append(("duzenek", f, f"kontak{k}", 1, 1, 1))

def rig_radius(shape):
    return shape[0] * 0.22, shape[0] * 0.40

def work(item):
    src, f, label, rows, cols, red = item
    try:
        im = imread(f, red)
        if src == "duzenek":
            rmin, rmax = rig_radius(im.shape)
            dets = inspect_image(im, 1, 1, rmin, rmax)
        else:
            dets = [d for d in inspect_image(im, rows, cols) if d["ok"]] if rows > 1 else []
            if len(dets) < 8:   # kalip degil: tekli / yakin cekim dene
                m = min(im.shape[:2])
                dets = [d for d in inspect_image(im, 1, 3, m * 0.22, m * 0.62) if d["ok"]]
        out = []
        base_name = os.path.splitext(os.path.basename(f))[0]
        os.makedirs(f"{OUT}/crops/{src}", exist_ok=True)
        for di, d in enumerate(dets):
            b = d["base"]
            for ci, (a, s, c) in enumerate(d["contacts"]):
                name = f"{src}/{base_name}_d{di:02d}_k{ci}.png"
                cv2.imwrite(f"{OUT}/crops/{name}", c)
                out.append(dict(file=name, src=src, image=base_name, det=di, k=ci, label=label,
                                angle=round(a, 1), score=round(s, 3), ok=int(d["ok"]),
                                cx=round(b[0]), cy=round(b[1]), r=round(b[2]), red=red, ndet=len(dets)))
        return out
    except Exception as e:
        import traceback; traceback.print_exc()
        return []

if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(work, SOURCES, chunksize=2)):
            rows += r
            if i % 25 == 0: print(i, len(SOURCES), len(rows), flush=True)
    with open(f"{OUT}/crops.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("bitti", len(rows))
