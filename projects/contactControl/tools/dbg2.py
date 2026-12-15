import sys, cv2, numpy as np
from common import *
S = sys.argv[1]
im = imread("C:/Users/abdullah.yuksel/Desktop/kontak/kontak_yaylı/20260430_143908.jpg", 2)
rmin, rmax = layout_radius(im.shape, 5, 3)
ds = find_detectors(im, rmin, rmax, 15)
p = polar(im, detector_base(im, ds[0]))
ws = [template_window(p, a) for a, _ in contact_angles(p)]
print([w.shape for w in ws])
cv2.imwrite(S + "/seeds.jpg", cv2.hconcat(ws))
