import sys, cv2, numpy as np
from common import *
from extract import rig_radius
out = sys.argv[1]; ims = []
for f in sys.argv[2:]:
    im = imread(f); rmin, rmax = rig_radius(im.shape)
    for d in inspect_image(im, 1, 1, rmin, rmax):
        cx, cy, r = d["base"]; R = d["rim"]
        cv2.circle(im, (int(R[0]), int(R[1])), int(R[2]), (255, 0, 0), 2)
        cv2.circle(im, (int(cx), int(cy)), int(r), (0, 255, 0), 2)
        for a, s, c in d["contacts"]:
            t = np.deg2rad(a); cv2.circle(im, (int(cx + .8 * r * np.cos(t)), int(cy + .8 * r * np.sin(t))), 25, (0, 0, 255), 2)
            cv2.putText(im, "%.2f" % s, (int(cx + .8 * r * np.cos(t)) + 25, int(cy + .8 * r * np.sin(t))), 0, 0.8, (0, 255, 255), 2)
        ims.append(cv2.resize(im[:, 360:1560], (600, 540)))
cv2.imwrite(out, cv2.hconcat(ims))
