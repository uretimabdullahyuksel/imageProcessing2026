"""Tam akis (Python pipeline) ile siniflandirici karsilastirmasi. Kullanim: eval_tray.py <kontak_cls.onnx>
- kalip yayli (Desktop/kontak/kontak_yayli, tam kalip): yanlis NOK dedektor / kontak
- kalip yaysiz: yakalanan yaysiz kontak
- AF video8 (egitimde yok): uzlasi etiketiyle uyum
- rig (resim basina 1 yaysiz): NOK yakalanan resim, coklu isaret"""
import os, sys, glob, csv, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import imread
from pipeline import Inspector, ROOT, THR
from build_af import grid
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"

if __name__ == "__main__":
    ins = Inspector(cls=sys.argv[1]); R = {}
    def tray(folder):
        nd = bad_d = bad_k = nk = eks = ni = 0
        for f in sorted(glob.glob(DESK + "/" + folder + "/*.jpg")):
            im = imread(f); sc = min(1, 4000 / max(im.shape[:2]))
            if sc < 1: im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            dets, _, _ = ins.inspect(im, 5, 3)
            ni += 1; eks += 15 - sum(len(d["contacts"]) == 4 for d in dets)
            if len(dets) < 13: continue
            for d in dets:
                if len(d["contacts"]) != 4: continue
                fl = sum(k["p"] >= THR for k in d["contacts"]); nd += 1; nk += 4; bad_d += fl > 0; bad_k += fl
        return dict(resim=ni, eksik_dedektor=eks, dedektor=nd, isaretli_dedektor=bad_d, kontak=nk, isaretli_kontak=bad_k)
    R["yayli"] = tray("kontak_yaylı"); print(R, flush=True)
    R["yaysiz"] = tray("kontak_yaysız"); print(R, flush=True)
    lab = {}
    for r in csv.DictReader(open(ROOT + "/dataset/hr/meta_af.csv", encoding="utf-8")):
        lab[(r["det"], int(r["ang"]))] = int(r["label"])
    ok = n = miss = alarm = eks = 0
    for f in sorted(glob.glob(ROOT + "/images/af/video8_*.jpg")):
        dets, _, _ = ins.inspect(imread(f), 5, 3); eks += 15 - sum(len(d["contacts"]) == 4 for d in dets)
        if len(dets) != 15: continue
        grid(dets)
        for d in dets:
            if len(d["contacts"]) != 4: continue
            for k in d["contacts"]:
                y = lab.get((f"{d['rc'][0]}-{d['rc'][1]}", k["num"]))
                if y is None: continue
                p = k["p"] >= THR; n += 1; ok += p == y; miss += y and not p; alarm += p and not y
    R["af_video8"] = dict(eksik_dedektor=eks, kontak=n, uyum=ok, kacan=miss, alarm=alarm); print(R, flush=True)
    imgs = yak = coklu = 0
    for f in sorted(glob.glob(ROOT + "/images/kontak*/*.jpg")):
        dets, _, _ = ins.inspect(imread(f), 1, 1)
        if not dets or len(dets[0]["contacts"]) != 4: continue
        fl = sum(k["p"] >= THR for k in dets[0]["contacts"]); imgs += 1; yak += fl > 0; coklu += fl > 1
    R["rig"] = dict(resim=imgs, nok_yakalanan=yak, coklu_isaret=coklu)
    print(json.dumps(R, ensure_ascii=False))
    json.dump(R, open(os.path.splitext(sys.argv[1])[0] + "_eval.json", "w"), ensure_ascii=False)
