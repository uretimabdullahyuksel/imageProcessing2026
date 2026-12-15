"""AF-1010D 15'li kalibi (images/af: eski 1-6.jpg, 14.12 fotolari, video 7/8 kareleri) -> dataset/hr/meta_af.csv.
Ayni kalip, farkli acilar; bazi kontaklarda yay yok (kullanici 2026-12-14). Elle etiket yok: her fiziksel kontak
(satir, sutun, K numarasi) icin butun gorunumlerde cogunluk oyu etiket olur (cok-gorunumlu uzlasi).
Kullanim: build_af.py"""
import os, sys, glob, csv, collections, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import imread
from pipeline import Inspector, ROOT, THR

def grid(dets):
    r = np.mean([d["r"] for d in dets]); rows = []
    for d in sorted(dets, key=lambda d: d["center"][1]):
        if rows and d["center"][1] - np.mean([x["center"][1] for x in rows[-1]]) <= 0.9 * r: rows[-1].append(d)
        else: rows.append([d])
    for i, row in enumerate(rows):
        for j, d in enumerate(sorted(row, key=lambda d: d["center"][0])): d["rc"] = (i + 1, j + 1)

if __name__ == "__main__":
    ins = Inspector(); out = ROOT + "/dataset/hr"
    files = sorted(glob.glob(ROOT + "/images/af/*.jpg"))
    items = []; votes = collections.defaultdict(list)
    for f in files:
        im = imread(f); dets, _, _ = ins.inspect(im, 5, 3)
        if len(dets) != 15: print("atlandi", f, len(dets)); continue
        grid(dets); g = os.path.splitext(os.path.basename(f))[0]
        for d in dets:
            if len(d["contacts"]) != 4: continue
            for k in d["contacts"]:
                key = (*d["rc"], k["num"]); n = f"af_{g}_r{key[0]}c{key[1]}k{key[2]}"
                cv2.imwrite(f"{out}/img/{n}.png", k["crop"])
                items.append((n, g, key, k["p"])); votes[key].append(k["p"] >= THR)
        print(g, flush=True)
    rows = []
    for n, g, key, p in items:
        v = votes[key]; frac = sum(v) / len(v)
        rows.append(dict(file=f"img/{n}.png", src="af", group=g, det=f"{key[0]}-{key[1]}", label=int(frac >= 0.5),
                         ang=key[2], p0=round(p, 3), margin=round(abs(frac - 0.5) * 2, 3)))
    keys = ["file", "src", "group", "det", "label", "ang", "p0", "margin"]
    with open(out + "/meta_af.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("gorunum", len({r["group"] for r in rows}), "kesit", len(rows), "yaysiz kontak", sum(sum(v) / len(v) >= 0.5 for v in votes.values()))
    for key in sorted(votes):
        v = votes[key]; fr = sum(v) / len(v)
        if 0 < fr < 1: print("  tartismali", key, f"{sum(v)}/{len(v)}")
