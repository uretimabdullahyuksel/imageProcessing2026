import sys, glob, cv2, numpy as np
from common import *
fs = sys.argv[1:]
for f in fs:
    im = imread(f, 2)
    rmin, rmax = layout_radius(im.shape, 5, 3)
    for d in find_detectors(im, rmin, rmax, 15):
        b = detector_base(im, d); p = polar(im, b)
        cs = find_contacts(p)
        if len(cs) < 4: continue
        a = np.array([c[0] for c in cs]) * 360 / POLAR_W
        gaps = np.diff(np.r_[a, a[0] + 360])
        rs = [round(c[1] / POLAR_H * POLAR_RMAX, 2) for c in cs]
        print(np.round(gaps).astype(int), rs)
