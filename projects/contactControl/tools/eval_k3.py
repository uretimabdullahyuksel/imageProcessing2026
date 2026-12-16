"""3 kontakli dedektor fotograflarinda (doc/3 kontak) modeli olcer.

Kullanim: NCONT=3 python tools/eval_k3.py [cls.onnx] [kesit_klasoru]
  yayli/   : tum kontaklar yayli
  yaysız/  : etiket_oneri.json'daki noktalara yakin kontaklar yaysiz, digerleri yayli
Kesit klasoru verilirse her kontagin 224'luk kesiti ve k3_meta.csv (file,label,p,...) yazilir.
"""
import csv
import json
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
from common import imread  # noqa: E402
from pipeline import ROOT, THR, NCONT, Inspector  # noqa: E402

base = os.path.join(ROOT, "doc", "3 kontak")
cls = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/models/kontak_cls.onnx"
cdir = sys.argv[2] if len(sys.argv) > 2 else None
if cdir:
    os.makedirs(cdir, exist_ok=True)
ins = Inspector(cls=cls)
lab = json.load(open(os.path.join(base, "yaysız", "etiket_oneri.json"), encoding="utf-8"))
jobs = [("yayli", f, []) for f in sorted(os.listdir(os.path.join(base, "yaylı"))) if f.lower().endswith(".jpg")]
jobs += [("yaysiz", f, pts) for f, pts in sorted(lab.items())]
ONLY_TEST = os.environ.get("K3_ONLY_TEST") == "1"   # yalniz test fotograflari (egitimde gorulmeyen oturumlar)
if ONLY_TEST:
    jobs = [j for j in jobs if os.path.splitext(j[1])[0].split("_")[1] >= ("142522" if j[0] == "yaysiz" else "142802")]

rows = []
tot = dict(det=0, eksik=0, yay_k=0, yay_alarm=0, ys_k=0, ys_yakala=0, ys_kayip=0, img_ok_dogru=0, img_yayli=0,
           det_nok_yakalanan=0, det_nok=0, det_ok_alarm=0, det_ok=0, fazla=0)
for kind, f, pts in jobs:
    img = imread(os.path.join(base, "yaylı" if kind == "yayli" else "yaysız", f))
    dets, sc, _ = ins.inspect(img, 5, 3)
    if len(dets) < 15:   # tek dedektor yakin cekimi: sahada olmayan goruntu
        print(f"{kind} {f}: ATLANDI (yakin cekim, det={len(dets)})", flush=True)
        continue
    used = set()
    # her etiket noktasi yalniz en yakin TEK kontaga atanir (komsu dedektorlerin kontaklari birbirine cok yakin olabiliyor);
    # yaricap kutunun uzun kenarina gore (dikey/yatay kontak kutusu dar)
    allk = [(di, ki, k) for di, d in enumerate(dets) for ki, k in enumerate(d["contacts"])]
    ysk = {}
    for i, (x, y) in enumerate(pts):
        best = None
        for di, ki, k in allk:
            cx, cy = k["center"][0] / sc, k["center"][1] / sc
            L = max(k["box"][2] - k["box"][0], k["box"][3] - k["box"][1]) / sc
            dd = math.hypot(x - cx, y - cy)
            if dd < 0.7 * L and (best is None or dd < best[0]):
                best = (dd, di, ki)
        if best:
            ysk[(best[1], best[2])] = True
            used.add(i)
    for di, d in enumerate(dets):
        tot["det"] += 1
        tot["eksik"] += len(d["contacts"]) < NCONT
        has_ys = False
        for ki, k in enumerate(d["contacts"]):
            y = 1 if (di, ki) in ysk else 0
            has_ys |= bool(y)
            if y:
                tot["ys_k"] += 1
                tot["ys_yakala"] += k["p"] >= THR
            else:
                tot["yay_k"] += 1
                tot["yay_alarm"] += k["p"] >= THR
            name = f"k3_{kind}_{os.path.splitext(f)[0]}_{di}_{ki}.png"
            if cdir:
                cv2.imwrite(os.path.join(cdir, name), k["crop"])
            test = os.path.splitext(f)[0].split("_")[1] >= ("142522" if kind == "yaysiz" else "142802")
            rows.append(dict(file=name, group=f, kind=kind, det=di, label=y, p=round(k["p"], 4),
                             split="k3_test" if test else "k3"))
        if has_ys:
            tot["det_nok"] += 1
            tot["det_nok_yakalanan"] += not d["ok"]
        elif len(d["contacts"]) >= NCONT:   # fazla kontak (komsunun kontagi) da yanlis NOK sayilir
            tot["det_ok"] += 1
            tot["det_ok_alarm"] += not d["ok"]
            tot["fazla"] += len(d["contacts"]) > NCONT
    tot["ys_kayip"] += len(pts) - len(used)
    print(f"{kind} {f}: det={len(dets)} kontak={sum(len(d['contacts']) for d in dets)} "
          f"alarm={sum(1 for d in dets for k in d['contacts'] if k['p'] >= THR)} etiket={len(pts)} eslesen={len(used)}",
          flush=True)

if cdir:
    with open(os.path.join(cdir, "k3_meta.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print("\nOZET", cls)
print(f"dedektor={tot['det']}  eksik_kontakli={tot['eksik']}")
print(f"yayli kontak: {tot['yay_k']}  yanlis alarm: {tot['yay_alarm']}")
print(f"yaysiz kontak (bulunan): {tot['ys_k']}  yakalanan: {tot['ys_yakala']}  "
      f"hic bulunamayan yaysiz etiket: {tot['ys_kayip']}")
print(f"yaysizli dedektor: {tot['det_nok']}  NOK verilen: {tot['det_nok_yakalanan']}")
print(f"tam yayli dedektor: {tot['det_ok']}  yanlis NOK: {tot['det_ok_alarm']}  (fazla kontak: {tot['fazla']})")
