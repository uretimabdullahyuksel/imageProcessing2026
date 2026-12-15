import sys, cv2, numpy as np
from common import *
S = sys.argv[1]
im = imread("C:/Users/abdullah.yuksel/Desktop/kontak/kontak_yaylı/20260430_143908.jpg", 2)
rmin, rmax = layout_radius(im.shape, 5, 3)
ds = find_detectors(im, rmin, rmax, 15)
outs = []
for k in range(4):
    b = detector_base(im, ds[k]); p = polar(im, b)
    prof = metal_profile(p)
    vis = p.copy()
    for i in range(POLAR_W):
        cv2.line(vis, (POLAR_H - 1, i), (POLAR_H - 1 - int(prof[i] * 200), i), (0, 0, 255), 1)
    for a, s in contact_angles(p):
        cv2.line(vis, (0, int(a)), (POLAR_H, int(a)), (0, 255, 0), 3)
    cv2.line(vis, (int(POLAR_H*0.66),0), (int(POLAR_H*0.66),POLAR_W), (255,0,0), 1); cv2.line(vis, (int(POLAR_H*0.90),0), (int(POLAR_H*0.90),POLAR_W), (255,0,0), 1)
    outs.append(cv2.resize(vis, (POLAR_H, 720)))
    print(k, [int(v) for v in ds[k]], [int(v) for v in b])
cv2.imwrite(S + "/dbg.jpg", cv2.hconcat(outs))
