"""Deneme: goruntuyu yapay dondur, OCR kutu acilarindan donusu bul, geri cevir, oku."""
import re, time
from pathlib import Path
import cv2, numpy as np
from rapidocr import RapidOCR

eng = RapidOCR(params={"Global.log_level": "error"})

def rotate(img, deg):
    h, w = img.shape[:2]; c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - c[0]; M[1, 2] += nh / 2 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), borderMode=cv2.BORDER_REPLICATE)

def text_angle(img):
    """Yazi satirlarinin baskin acisi (derece, 0..180). Uzun kutularin acilarinin agirlikli ortalamasi."""
    boxes = eng(img, use_det=True, use_cls=False, use_rec=False).boxes
    vs = []
    for b in boxes:
        e1, e2 = b[1] - b[0], b[2] - b[1]
        e, other = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
        L = np.linalg.norm(e)
        if L < 3 * np.linalg.norm(other):   # sadece belirgin yatay satirlar
            continue
        a = np.arctan2(e[1], e[0])
        vs.append(L * np.exp(2j * a))       # 180 derece belirsizligi: aciyi ikiyle carp
    if not vs:
        return None, 0
    s = np.sum(vs)
    # ortalamadan sapmayi azaltmak icin: ortalamaya yakin olanlarla tekrar
    mean = np.angle(s) / 2
    vs2 = [v for v in vs if abs(np.angle(v * np.exp(-2j * mean))) < np.deg2rad(20)]
    mean = np.angle(np.sum(vs2)) / 2
    return np.rad2deg(mean), len(vs2)

def read(img):
    r = eng(img, use_det=True, use_cls=False, use_rec=True)
    return list(r.txts or []), list(r.scores or [])

for f in sorted(Path("images").rglob("*.jpg")):
    if f.parent.name == "4240" and f.stem == "2":
        continue
    src = cv2.imread(str(f))
    s = 1600 / max(src.shape[:2]); src = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for A in (0, 37, 95, 160, 250):
        t0 = time.time()
        img = rotate(src, A)
        ang, n = text_angle(img)          # goruntudeki satir acisi (x ekseninden, saat yonunde +)
        best = None
        for cand in (ang, ang + 180):
            fixed = rotate(img, cand)     # cv2 pozitif aci = saat yonu tersine
            txts, sc = read(fixed)
            hit = sum(1 for t in txts if "teknim" in t.lower() or re.search(r"T[FS]D-\d{4}", t))
            score = hit * 10 + float(np.mean(sc) if sc else 0)
            if best is None or score > best[0]:
                best = (score, cand, txts)
        model = next((t for t in best[2] if re.search(r"T[FS]D-\d{4}", t)), "-")
        lot = next((t for t in best[2] if re.fullmatch(r"\d{10}", t.replace(" ", ""))), "-")
        print(f"{f.parent.name}/{f.stem}  verilen={A:4d}  bulunan_satir_acisi={ang:7.1f} (n={n})  "
              f"duzeltme={best[1]%360:6.1f}  model={model:10s} lot={lot:12s} {time.time()-t0:.1f}s")
