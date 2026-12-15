"""Deneme: ortadaki siyah baski dairesini HoughCircles ile bul, debug resmi kaydet."""
import sys
from pathlib import Path
import cv2, numpy as np

root = Path("images"); out = Path("debug"); out.mkdir(exist_ok=True)
for f in sorted(root.rglob("*.jpg")):
    img = cv2.imread(str(f)); h, w = img.shape[:2]
    s = 800 / max(h, w); small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
    m = min(small.shape[:2])
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=20, param1=100, param2=40,
                          minRadius=int(m*0.12), maxRadius=int(m*0.5))
    vis = small.copy()
    if cs is not None:
        for i, (x, y, r) in enumerate(np.round(cs[0][:6]).astype(int)):
            cv2.circle(vis, (x, y), r, (0, 255, 0) if i == 0 else (0, 0, 255), 2)
            cv2.putText(vis, str(i), (x + r - 10, y), 0, 0.7, (0, 255, 255), 2)
        print(f, [tuple(np.round(c).astype(int)) for c in cs[0][:6]])
    cv2.imwrite(str(out / f"circle_{f.parent.name}_{f.stem}.jpg"), vis)
