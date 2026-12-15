"""Saha goruntuleri (doc/Kontak Kontrol Sonuclari, 2026-12-14) -> dataset/hr/meta_field.csv.
Kullanici: cekilenlerin hicbirinde yaysiz yoktu -> butun kontaklar etiket 0. Test: TEST listesindeki goruntuler."""
import os, sys, glob, csv, cv2
sys.path.insert(0, os.path.dirname(__file__))
from common import imread
from pipeline import Inspector, ROOT
TEST = {"154921_814", "155532_036", "160231_620_NOK", "160106_546_NOK"}
if __name__ == "__main__":
    ins = Inspector(); out = ROOT + "/dataset/hr"; B = ROOT + "/doc/Kontak Kontrol Sonuçları/"
    fs = sorted(glob.glob(B + "Duzeltmeler/*/*[0-9].jpg")) + [f for f in sorted(glob.glob(B + "Resimler/*/*.jpg"))
         if os.path.getsize(f) not in {os.path.getsize(g) for g in glob.glob(B + "Duzeltmeler/*/*[0-9].jpg")}]
    rows = []
    for f in fs:
        g = os.path.splitext(os.path.basename(f))[0]
        dets, _, _ = ins.inspect(imread(f), 5, 3)
        for i, d in enumerate(dets):
            for j, k in enumerate(d["contacts"]):
                n = f"field_{g}_d{i}k{j}"; cv2.imwrite(f"{out}/img/{n}.png", k["crop"])
                rows.append(dict(file=f"img/{n}.png", src="field", group=g, det=str(i), label=0, ang=j, p0=round(k["p"], 3), margin=1))
        print(g, len(dets), flush=True)
    with open(out + "/meta_field.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("kesit", len(rows))
