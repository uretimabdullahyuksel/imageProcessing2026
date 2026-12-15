"""Tekli dedektor fotograflarindan (12.05) YOLO akisiyla kesit: zamana gore ilk yari egitim, ikinci yari test."""
import os, glob, cv2, sys
sys.path.insert(0, os.path.dirname(__file__))
from pipeline import Inspector, ROOT
from common import imread
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"
ins = Inspector()
for lbl, folder in [("yayli", "tek_kontak_yayli/dedektor"), ("yaysiz", "tek_kontak_yaysiz/dedektor")]:
    fs = sorted(glob.glob(f"{DESK}/{folder}/*.jpg"))
    for i, f in enumerate(fs):
        part = "tek_train" if i < len(fs) // 2 else "tek_test"
        os.makedirs(f"{ROOT}/dataset/{part}/{lbl}", exist_ok=True)
        im = imread(f, 4)
        dets, sc, work = ins.inspect(im, 1, 1)
        for di, d in enumerate(dets):
            for k in d["contacts"]:
                cv2.imwrite(f"{ROOT}/dataset/{part}/{lbl}/{os.path.basename(f)[:-4]}_d{di}_k{k['num']}.png", k["crop"])
for part in ["tek_train", "tek_test"]:
    for lbl in ["yayli", "yaysiz"]:
        print(part, lbl, len(glob.glob(f"{ROOT}/dataset/{part}/{lbl}/*.png")))
