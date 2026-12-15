import sys, csv, random, cv2, numpy as np
OUT = "../dataset"
rows = list(csv.DictReader(open(OUT + "/crops.csv", encoding="utf-8")))
from collections import Counter
print(Counter((r["src"], r["label"]) for r in rows))
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
def g(src, n=24):
    sel = random.sample([r for r in rows if r["src"] == src], n)
    ims = [cv2.resize(cv2.imread(OUT + "/crops/" + r["file"]), (120, 120)) for r in sel]
    return cv2.vconcat([cv2.hconcat(ims[i:i + 12]) for i in range(0, n, 12)])
cv2.imwrite(sys.argv[1], cv2.vconcat([g("tepsi_yayli"), np.zeros((10, 1440, 3), np.uint8) + 255, g("tepsi_yaysiz")]))
cv2.imwrite(sys.argv[2], cv2.vconcat([g("tek_yayli"), np.zeros((10, 1440, 3), np.uint8) + 255, g("tek_yaysiz"), np.zeros((10, 1440, 3), np.uint8) + 255, g("duzenek")]))
