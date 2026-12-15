"""Bagimsiz degerlendirme (ONNX modelleriyle, C# ile ayni akis)."""
import os, sys, glob, collections, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from pipeline import Inspector, THR, draw, ROOT
from common import imread
S = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/eval_out"
CLS = sys.argv[2] if len(sys.argv) > 2 else ROOT + "/models/kontak_cls.onnx"
DET = sys.argv[3] if len(sys.argv) > 3 else ROOT + "/models/kontak_det.onnx"
os.makedirs(S, exist_ok=True)
ins = Inspector(DET, CLS)
print("cls:", CLS, " det:", DET)

# 1) tekli dedektor kesitleri (sadece siniflandirici)
for part, lbl, y in [(p_, l_, y_) for p_ in ["test_tek", "tek_test"] for l_, y_ in [("yayli", 0), ("yaysiz", 1)]]:
    fs = sorted(glob.glob(ROOT + f"/dataset/{part}/{lbl}/*.png"))
    p = np.concatenate([ins.run_cls([cv2.imread(f) for f in fs[i:i + 64]]) for i in range(0, len(fs), 64)])
    wrong = ((p >= THR) != y).sum()
    print(f"{part} {lbl}: {len(fs)} kesit, hatali {wrong} (0.3 esikte {((p >= 0.3) != y).sum()})  p ort {p.mean():.3f}", flush=True)

# 2) duzenek: tam akis
RIG = "D:/git/imageProcessing/projects/contactControl/images"
stats = collections.Counter(); nummap = collections.defaultdict(collections.Counter)
for k in range(1, 5):
    fs = sorted(glob.glob(RIG + f"/kontak{k}/*.jpg"))
    for i, f in enumerate(fs):
        im = imread(f)
        dets, sc, work = ins.inspect(im, 1, 1)
        if not dets or not dets[0]["complete"]:
            stats["eksik_kontak"] += 1
            if not dets: continue
        d = dets[0]
        miss = [c for c in d["contacts"] if c["p"] >= THR]
        stats[f"yaysiz_sayisi={len(miss)}"] += 1
        if d["contacts"]:
            ps = sorted(c["p"] for c in d["contacts"])
            stats["en_yuksek_p<0.5"] += ps[-1] < 0.5
            stats["ikinci_p>=0.3"] += len(ps) > 1 and ps[-2] >= 0.3
        if d["contacts"]:
            worst = max(d["contacts"], key=lambda c: c["p"])
            nummap[k][worst["num"] if d["connector"] else "konnektor_yok"] += 1
        if i < 3: cv2.imwrite(f"{S}/duzenek_k{k}_{i}.jpg", draw(work, dets))
print("duzenek:", dict(stats))
for k in range(1, 5): print(f"  klasor kontak{k}: en yaysiz gorunen numara -> {dict(nummap[k])}")
