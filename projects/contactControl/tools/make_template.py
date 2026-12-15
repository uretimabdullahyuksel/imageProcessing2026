"""Kontak sablonu uretir: once metal profiliyle (sablonsuz), sonra kendi kendini iyilestirerek."""
import sys, cv2, numpy as np, common
from common import *
f = sys.argv[1]; rows, cols = int(sys.argv[2]), int(sys.argv[3]); seed_det = int(sys.argv[4])
im = imread(f, 2)
rmin, rmax = layout_radius(im.shape, rows, cols)
dets = [detector_base(im, d) for d in find_detectors(im, rmin, rmax, rows * cols)]
polars = [polar(im, b) for b in dets]
# tohum: secilen dedektorun metal profili ile 4 kontagi
seed = [template_window(polars[seed_det], a) for a, _ in contact_angles(polars[seed_det])]
tmpl = np.mean(seed, axis=0).astype(np.uint8)
for it in range(3):
    wins, scores = [], []
    for p in polars:
        for a, s in match_contacts(p, tmpl):
            wins.append(template_window(p, a)); scores.append(s)
    scores = np.array(scores)
    good = [w for w, s in zip(wins, scores) if s > np.percentile(scores, 30)]
    tmpl = np.mean(good, axis=0).astype(np.uint8)
    print("iter", it, "skor medyan %.2f min %.2f" % (np.median(scores), scores.min()))
cv2.imwrite(common.TEMPLATE_PATH, tmpl)
cv2.imwrite(sys.argv[5] + "/template.png", cv2.resize(tmpl, None, fx=2, fy=2))
