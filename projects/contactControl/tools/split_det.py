"""det_rf/all -> det_rf/train, det_rf/val (zamana gore: her sinifta son %15 kaynak resim val)."""
import os, glob, shutil, collections
D = os.path.join(os.path.dirname(__file__), "..", "dataset", "det_rf")
DESK = "C:/Users/abdullah.yuksel/Desktop/kontak"
cls = {}
for d in ["kontak_yaylı", "kontak_yaysız"]:
    for f in glob.glob(f"{DESK}/{d}/*.jpg"): cls[os.path.splitext(os.path.basename(f))[0]] = d
def val_keys():
    by = collections.defaultdict(list)
    for k, c in cls.items(): by[c].append(k)
    v = set()
    for c, ks in by.items():
        ks.sort(); v |= set(ks[int(len(ks) * 0.85):])
    return v
if __name__ == "__main__":
    V = val_keys()
    for s in ["train", "val"]:
        for t in ["images", "labels"]: os.makedirs(f"{D}/{s}/{t}", exist_ok=True)
    n = collections.Counter()
    for f in glob.glob(f"{D}/all/images/*.jpg"):
        b = os.path.basename(f)[:-4]; key = b.rsplit("_d", 1)[0]
        s = "val" if key in V else "train"; n[s] += 1
        shutil.copy(f, f"{D}/{s}/images/"); shutil.copy(f"{D}/all/labels/{b}.txt", f"{D}/{s}/labels/")
    open(f"{D}/data.yaml", "w").write(f"path: {os.path.abspath(D)}\ntrain: train/images\nval: val/images\nnames:\n  0: kontak\n  1: konnektor\n")
    print(n)
