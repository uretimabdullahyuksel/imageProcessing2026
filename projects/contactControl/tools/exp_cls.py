"""Arastirma: siniflandirici deneyleri (dataset/hr). Kullanim: exp_cls.py <ad> <arch> <in> <epochs> [gray] [rig]
Test: tray-val (zaman), tek ikinci yari, rig (egitimde yoksa hepsi; rig ile egitimde klasor bazli 4 kat)."""
import os, sys, csv, random, json, numpy as np, cv2, torch, torch.nn as nn, torchvision
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(__file__))
from split_det import val_keys
from train_cls import augment
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
torch.set_num_threads(6)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def load():
    rows = list(csv.DictReader(open(ROOT + "/dataset/hr/meta.csv", encoding="utf-8")))
    V = val_keys()
    tek_groups = sorted({r["group"] for r in rows if r["src"] == "tek"})
    tek_tr = set(tek_groups[::2])   # zaman sirasina gore donusumlu (iki sinif da iki yarida)
    for r in rows:
        r["label"] = int(r["label"]); r["path"] = ROOT + "/dataset/hr/" + r["file"]
        if r["src"] == "tray": r["split"] = "val" if r["group"] in V else "train"
        elif r["src"] == "tek": r["split"] = "train" if r["group"] in tek_tr else "test"
        else: r["split"] = "rig"; r["fold"] = r["group"].split("_")[0]
    af = ROOT + "/dataset/hr/meta_af.csv"   # AF kalibi, cok-gorunumlu uzlasi etiketi (build_af.py); video8 test
    if os.path.exists(af):
        for r in csv.DictReader(open(af, encoding="utf-8")):
            r["label"] = int(r["label"]); r["path"] = ROOT + "/dataset/hr/" + r["file"]
            r["split"] = "af_test" if r["group"].startswith("video8") else "af"; rows.append(r)
    fd = ROOT + "/dataset/hr/meta_field.csv"   # saha 2026-12-14, hepsi yayli (build_field.py)
    if os.path.exists(fd):
        from build_field import TEST
        for r in csv.DictReader(open(fd, encoding="utf-8")):
            r["label"] = int(r["label"]); r["path"] = ROOT + "/dataset/hr/" + r["file"]
            r["split"] = "field_test" if r["group"] in TEST else "field"; rows.append(r)
    k3 = ROOT + "/dataset/k3/k3_meta.csv"   # 3 kontakli tip, 2026-12-15 telefon (eval_k3.py); test = ayri cekim oturumlari
    if os.path.exists(k3):
        for r in csv.DictReader(open(k3, encoding="utf-8")):
            r["label"] = int(r["label"]); r["path"] = ROOT + "/dataset/k3/" + r["file"]; r["src"] = "k3"; rows.append(r)
    return rows

def field_like(im, rng=random):
    """saha kamerasi benzetimi: dusuk cozunurluk, bulaniklik, asiri pozlama (patlayan beyazlar)"""
    h, w = im.shape[:2]; f = rng.uniform(0.35, 0.6)
    im = cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.6, 1.4)).astype(np.float32)
    im = np.clip(im * rng.uniform(1.2, 1.8) + rng.uniform(0, 25), 0, 255)
    return im.astype(np.uint8)

class Prep:
    def __init__(self, size, gray): self.size, self.gray = size, gray
    def __call__(self, bgr):
        im = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self.gray: im = np.repeat(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, :, None], 3, 2)
        rgb = im[:, :, ::-1].astype(np.float32) / 255.0
        return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())

class DS(Dataset):
    def __init__(self, rows, prep, aug): self.rows, self.prep, self.aug, self.fa = rows, prep, aug, FIELD_AUG  # Windows spawn: bayrak nesnede tasinir
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        im = cv2.imread(self.rows[i]["path"])
        if self.aug:
            if self.fa and self.rows[i]["src"] != "field" and random.random() < 0.4: im = field_like(im)
            im = augment(im)
        return self.prep(im), self.rows[i]["label"]

def make(arch):
    W = torchvision.models
    if arch == "mnv3s": m = W.mobilenet_v3_small(weights="IMAGENET1K_V1"); m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    elif arch == "mnv3l": m = W.mobilenet_v3_large(weights="IMAGENET1K_V2"); m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    elif arch == "r18": m = W.resnet18(weights="IMAGENET1K_V1"); m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "effb0": m = W.efficientnet_b0(weights="IMAGENET1K_V1"); m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    return m

def predict(m, rows, prep, bs=64):
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            P.append(torch.softmax(m(torch.stack([prep(cv2.imread(r["path"])) for r in rows[i:i + bs]])), 1)[:, 1].numpy())
    return np.concatenate(P) if P else np.zeros(0)

LR = 6e-4
FIELD_AUG = False
def train(tr, prep, arch, epochs, log, base=None):
    ys = np.array([r["label"] for r in tr]); src = [r["src"] for r in tr]
    # her kaynak x sinif esit agirlik
    cnt = {}
    for s, y in zip(src, ys): cnt[(s, y)] = cnt.get((s, y), 0) + 1
    fw = float(os.environ.get("FIELD_W", "1"))   # saha (hepsi yayli) kaynaginin agirlik carpani
    kw = float(os.environ.get("K3_W", "1"))      # 3 kontakli tip kaynaginin agirlik carpani
    w = [(fw if s == "field" else kw if s == "k3" else 1.0) / cnt[(s, y)] for s, y in zip(src, ys)]
    dl = DataLoader(DS(tr, prep, True), batch_size=32, sampler=WeightedRandomSampler(w, len(tr), True), num_workers=5, persistent_workers=True)
    m = make(arch)
    if base: m.load_state_dict(torch.load(base, map_location="cpu"))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * len(dl))
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        m.train(); tl = 0
        for x, y in dl:
            opt.zero_grad(); l = lf(m(x), y); l.backward(); opt.step(); sch.step(); tl += l.item()
        log(f"  ep {ep} loss {tl / len(dl):.4f}")
    return m

def metrics(rows, p, thr=0.4):
    y = np.array([r["label"] for r in rows]); pr = p >= thr
    return dict(n=len(y), kacan=int((~pr & (y == 1)).sum()), n1=int((y == 1).sum()), alarm=int((pr & (y == 0)).sum()), n0=int((y == 0).sum()))

def rig_metrics(rows, p, thr=0.4):
    G = {}
    for r, pi in zip(rows, p): G.setdefault(r["group"], []).append((pi, r["label"], float(r["margin"])))
    top1 = sum(max(v)[1] == 1 for v in G.values())
    conf = [v for v in G.values() if v[0][2] >= 0.6]
    yak = sum(any(pi >= thr for pi, _, _ in v) for v in G.values())
    fazla = sum(sum(pi >= thr for pi, _, _ in v) > 1 for v in G.values())
    cy = [(pi, l) for v in conf for pi, l, _ in v]
    return dict(resim=len(G), nok_yakalanan=yak, coklu_isaret=fazla, top1_ayni=top1,
                guvenli_kacan=sum(pi < thr and l == 1 for pi, l in cy), guvenli_alarm=sum(pi >= thr and l == 0 for pi, l in cy), guvenli_n=len(conf))

if __name__ == "__main__":
    name, arch, size, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    gray = "gray" in sys.argv[5:]; use_rig = "rig" in sys.argv[5:]; final = "final" in sys.argv[5:]
    out = ROOT + "/research/exp/" + name; os.makedirs(out, exist_ok=True)
    lg = open(out + "/log.txt", "w", encoding="utf-8")
    def log(s): print(s, flush=True); lg.write(s + "\n"); lg.flush()
    random.seed(0); torch.manual_seed(0)
    rows = load(); prep = Prep(size, gray)
    tr = [r for r in rows if r["split"] == "train"]
    tests = {k: [r for r in rows if r["split"] == k] for k in ["val", "test"]}
    rig = [r for r in rows if r["split"] == "rig"]
    res = {"cfg": sys.argv[1:]}
    if "finetune2" in sys.argv[5:]:   # saha verisiyle ince ayar; saha testi + sahaya benzetilmis yaysiz testi
        base = sys.argv[sys.argv.index("finetune2") + 1]
        held = {"af_test", "field_test", "val", "test", "k3_test"}
        ev = {k: [r for r in rows if r["split"] == k] for k in ["field_test", "af_test", "val", "test", "k3_test"]}
        sim = [r for r in rows if r["split"] in ("af_test", "val", "test")]
        rng = random.Random(1); simd = ROOT + "/research/sim_field"; os.makedirs(simd, exist_ok=True)
        simr = []
        for i, r in enumerate(sim):
            p = f"{simd}/{i}.png"
            if not os.path.exists(p): cv2.imwrite(p, field_like(cv2.imread(r["path"]), rng))
            simr.append(dict(r, path=p))
        ev["sim_field"] = simr
        def evaluate(m, tag):
            out = {k: metrics(v, predict(m, v, prep)) for k, v in ev.items()}; log(tag + " " + json.dumps(out, default=int)); return out
        m0 = make(arch); m0.load_state_dict(torch.load(base, map_location="cpu")); evaluate(m0, "ONCE")
        allr = [r for r in rows if r["split"] not in held and (r["src"] != "rig" or float(r["margin"]) >= 0.6)]
        if "final" in sys.argv[5:]: allr = [r for r in rows if r["src"] != "rig" or float(r["margin"]) >= 0.6]
        LR = 2e-4; FIELD_AUG = True
        m = train(allr, prep, arch, epochs, log, base); m.eval(); evaluate(m, "SONRA")
        torch.save(m.state_dict(), out + "/model.pt")
        torch.onnx.export(m, torch.zeros(1, 3, size, size), out + "/kontak_cls.onnx", input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
        log("onnx yazildi"); sys.exit(0)
    if "finetune" in sys.argv[5:]:   # mevcut urun modelinden ince ayar: butun veri + AF (video8 haric), dusuk lr
        base = sys.argv[sys.argv.index("finetune") + 1]
        allr = [r for r in rows if r["split"] != "af_test" and (r["src"] != "rig" or float(r["margin"]) >= 0.6)]
        LR = 2e-4
        m = train(allr, prep, arch, epochs, log, base); m.eval()
        aft = [r for r in rows if r["split"] == "af_test"]
        res["af_test"] = metrics(aft, predict(m, aft, prep)); log(json.dumps(res, default=int))
        torch.save(m.state_dict(), out + "/model.pt")
        torch.onnx.export(m, torch.zeros(1, 3, size, size), out + "/kontak_cls.onnx", input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
        log("onnx yazildi"); sys.exit(0)
    if final:   # urun modeli: butun veri (rig belirsizler haric)
        allr = [r for r in rows if r["src"] != "rig" or float(r["margin"]) >= 0.6]
        m = train(allr, prep, arch, epochs, log); m.eval()
        torch.save(m.state_dict(), out + "/model.pt")
        torch.onnx.export(m, torch.zeros(1, 3, size, size), out + "/kontak_cls.onnx", input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
        log("onnx yazildi"); sys.exit(0)
    if not use_rig:
        m = train(tr, prep, arch, epochs, log)
        for k, rs in tests.items(): res[k] = metrics(rs, predict(m, rs, prep))
        p = predict(m, rig, prep); res["rig"] = rig_metrics(rig, p)
        torch.save(m.state_dict(), out + "/model.pt")
    else:
        prig = np.zeros(len(rig))
        for f in ["kontak1", "kontak2", "kontak3", "kontak4"]:
            log(f" kat {f}")
            idx = [i for i, r in enumerate(rig) if r["fold"] == f]
            m = train(tr + [r for r in rig if r["fold"] != f and float(r["margin"]) >= 0.6], prep, arch, epochs, log)
            prig[idx] = predict(m, [rig[i] for i in idx], prep)
            if f == "kontak4":
                for k, rs in tests.items(): res[k] = metrics(rs, predict(m, rs, prep))
        res["rig"] = rig_metrics(rig, prig)
    np.save(out + "/rig_p.npy", predict(m, rig, prep) if not use_rig else prig)
    log(json.dumps(res, ensure_ascii=False, default=int)); json.dump(res, open(out + "/res.json", "w"), default=int)
