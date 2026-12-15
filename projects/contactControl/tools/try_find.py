import sys, cv2
from common import *
out = sys.argv[1]; rows, cols = int(sys.argv[2]), int(sys.argv[3])
for i, f in enumerate(sys.argv[4:]):
    im = imread(f, 4)
    rmin, rmax = layout_radius(im.shape, rows, cols)
    ds = find_detectors(im, rmin, rmax, rows * cols)
    print(f[-26:], len(ds), sorted(int(d[2]) for d in ds))
    for k, (x, y, r) in enumerate(ds):
        cv2.circle(im, (int(x), int(y)), int(r), (0, 0, 255), 4); cv2.putText(im, str(k), (int(x), int(y)), 0, 2, (0, 255, 255), 4)
    cv2.imwrite(f"{out}/find_{i}.jpg", cv2.resize(im, None, fx=0.4, fy=0.4))
