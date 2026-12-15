"""Deneme: hizali goruntude LOT bolgesini bul. Goruntuyu farkli acilarla dondurup 10 haneli sayi ara."""
import re, sys
from pathlib import Path
import cv2, numpy as np
from rapidocr import RapidOCR
sys.path.insert(0, str(Path(__file__).parent))
from rotation_test import rotate  # noqa

eng = RapidOCR(params={"Global.log_level": "error"})
for f in sorted(Path("images").rglob("*.jpg")):
    src = cv2.imread(str(f)); s = 1600 / max(src.shape[:2]); src = cv2.resize(src, None, fx=s, fy=s)
    found = []
    for a in range(-80, 81, 10):
        r = eng(rotate(src, a), use_det=True, use_cls=False, use_rec=True)
        for t, sc in zip(r.txts or [], r.scores or []):
            d = t.replace(" ", "")
            if re.search(r"\d{8,}", d):
                found.append((a, d, round(float(sc), 2)))
    print(f, found)
