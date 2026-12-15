import sys, cv2, numpy as np
from common import *
out = sys.argv[1]; rows, cols = int(sys.argv[2]), int(sys.argv[3])
f = sys.argv[4]
im = imread(f, 2)
rmin, rmax = layout_radius(im.shape, rows, cols)
ds = find_detectors(im, rmin, rmax, rows * cols)
strips = []
for d in ds[:6]:
    b = refine_base(im, d)
    print([int(v) for v in d], "->", [int(v) for v in b])
    p = polar(im, b)
    strips.append(cv2.resize(p, (POLAR_H, 720)))
cv2.imwrite(out + "/polar.jpg", cv2.hconcat(strips))
