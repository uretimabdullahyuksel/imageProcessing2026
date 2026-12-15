"""Tam cozunurluklu kontak kesitleri: YOLO kontaklari calisma olceginde bulur, kesit orijinalden alinir."""
import os, sys, math, glob, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import imread
from pipeline import Inspector, ROOT

def crop_full(img, rc, pt, R, size=256, span=0.60):
    th = math.atan2(pt[1] - rc[1], pt[0] - rc[0])
    u = np.array([math.cos(th), math.sin(th)]); t = np.array([-math.sin(th), math.cos(th)])
    k = span * R / size
    A = np.c_[u * k, t * k]; b = np.array(pt) - A @ np.array([size / 2, size / 2])
    fl = cv2.INTER_AREA if k > 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(img, np.c_[A, b].astype(np.float32), (size, size), flags=fl | cv2.WARP_INVERSE_MAP)

def hires(ins, img, rows, cols, size=256, span=0.60):
    dets, sc, work = ins.inspect(img, rows, cols)
    out = []
    for di, d in enumerate(dets):
        cx, cy = d["center"]; R = d["r"] / sc
        for k in d["contacts"]:
            px, py = k["center"][0] / sc, k["center"][1] / sc
            out.append(dict(det=di, num=k["num"], p=k["p"], conn=d["connector"] is not None, R=R,
                            crop=crop_full(img, (cx / sc, cy / sc), (px, py), R, size, span)))
    return out

def montage(crops, cols=8, label=None):
    rows = (len(crops) + cols - 1) // cols; s = crops[0].shape[0]
    M = np.zeros((rows * s, cols * s, 3), np.uint8)
    for i, c in enumerate(crops): M[(i // cols) * s:(i // cols + 1) * s, (i % cols) * s:(i % cols + 1) * s] = c
    return M
