"""Bagimsiz test setleri: tekli dedektor (12.05) -> dataset/test_tek/<sinif>/  (sezgisel kontak konumu ile)."""
import os, glob, csv, cv2, numpy as np, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import *
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"
def contact_points(d):
    cx, cy, r = d["base"]
    return [(cx + 0.80 * r * np.cos(np.deg2rad(a)), cy + 0.80 * r * np.sin(np.deg2rad(a))) for a, _, _ in d["contacts"]]
if __name__ == "__main__":
    for lbl, folder, red in [("yayli", "tek_kontak_yayli/dedektor", 4), ("yaysiz", "tek_kontak_yaysiz/dedektor", 8)]:
        os.makedirs(f"{ROOT}/dataset/test_tek/{lbl}", exist_ok=True); n = 0
        for f in sorted(glob.glob(f"{DESK}/{folder}/*.jpg")):
            im = imread(f, red); m = min(im.shape[:2])
            for di, d in enumerate(inspect_image(im, 1, 1, m * 0.25, m * 0.55)):
                if not d["ok"]: continue
                for k, pt in enumerate(contact_points(d)):
                    cv2.imwrite(f"{ROOT}/dataset/test_tek/{lbl}/{os.path.basename(f)[:-4]}_d{di}_k{k}.png", canonical_crop(im, d["rim"][:2], pt, d["rim"][2])); n += 1
        print(lbl, n)
