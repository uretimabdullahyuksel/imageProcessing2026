import sys, cv2, numpy as np
from common import *
out = sys.argv[1]; rows, cols = int(sys.argv[2]), int(sys.argv[3]); f = sys.argv[4]; red = int(sys.argv[5])
im = imread(f, red)
res = analyze_image(im, rows, cols)
vis = im.copy(); lines = []
for b, cs in res:
    cx, cy, r = b
    cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 255, 0), 3)
    row = []
    for a, s, c in cs:
        t = a * 2 * np.pi / POLAR_W
        rr = 0.8 * r; cv2.circle(vis, (int(cx + rr * np.cos(t)), int(cy + rr * np.sin(t))), int(r * 0.12), (0, 0, 255), 3)
        row.append(cv2.resize(c, (128, 128)))
    while len(row) < 4: row.append(np.zeros((128,128,3),np.uint8))
    lines.append(cv2.hconcat(row))
cv2.imwrite(out + "/crops_vis.jpg", cv2.resize(vis, None, fx=1000/max(vis.shape[:2]), fy=1000/max(vis.shape[:2])))
cv2.imwrite(out + "/crops.jpg", cv2.vconcat(lines[:8]))
print(len(res), [len(cs) for _, cs in res])
