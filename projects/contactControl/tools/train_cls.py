"""Yayli / yaysiz kontak siniflandirici (MobileNetV3-small, ImageNet on egitimli). ONNX disa aktarir."""
import os, csv, glob, random, sys, io, numpy as np, cv2, torch, torch.nn as nn
import torchvision
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(__file__))
from split_det import val_keys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CLASSES = ["yayli", "yaysiz"]
IN = 128
torch.set_num_threads(4)

def load_rows():
    rows = list(csv.DictReader(open(ROOT + "/dataset/cls_all.csv", encoding="utf-8")))
    V = val_keys()
    tr = [(ROOT + "/dataset/cls_all/" + r["file"], CLASSES.index(r["label"])) for r in rows if r["image"] not in V]
    va = [(ROOT + "/dataset/cls_all/" + r["file"], CLASSES.index(r["label"])) for r in rows if r["image"] in V]
    # ek egitim klasorleri (farkli cekim/ortam): ROOT/dataset/<ad>/<sinif>/*.png, agirlik
    extra = []
    for name in os.environ.get("CLS_EXTRA", "").split(","):
        if not name: continue
        for c in CLASSES:
            extra += [(f, CLASSES.index(c)) for f in sorted(glob.glob(f"{ROOT}/dataset/{name}/{c}/*.png"))]
    return tr, va, extra

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def to_tensor(bgr):
    im = cv2.resize(bgr, (IN, IN), interpolation=cv2.INTER_AREA)
    rgb = im[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())

def augment(im):
    h, w = im.shape[:2]
    # afin: kucuk donme / kayma / olcek
    ang = random.uniform(-8, 8); sc = random.uniform(0.85, 1.15)
    M = cv2.getRotationMatrix2D((w / 2 + random.uniform(-8, 8), h / 2 + random.uniform(-8, 8)), ang, sc)
    im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    # dusuk cozunurluk benzetimi
    if random.random() < 0.7:
        f = random.uniform(0.3, 1.0)
        im = cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), random.uniform(0.5, 1.5))
    im = im.astype(np.float32)
    # parlaklik / kontrast / gama / renk
    im = im * random.uniform(0.6, 1.4) + random.uniform(-30, 30)
    im = im * np.array([random.uniform(0.85, 1.15) for _ in range(3)], np.float32)
    im = np.clip(im, 0, 255)
    g = random.uniform(0.7, 1.4); im = 255 * (im / 255) ** g
    if random.random() < 0.2:
        im = np.repeat(im.mean(axis=2, keepdims=True), 3, axis=2)
    if random.random() < 0.3:
        im = im + np.random.randn(*im.shape) * random.uniform(2, 8)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        _, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 90)]); im = cv2.imdecode(enc, 1)
    return im

class DS(Dataset):
    def __init__(self, items, aug): self.items, self.aug = items, aug
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        f, y = self.items[i]
        im = cv2.imread(f)
        if self.aug: im = augment(im)
        return to_tensor(im), y

def make_model():
    m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(CLASSES))
    return m

def evaluate(m, items, bs=64):
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            x = torch.stack([to_tensor(cv2.imread(f)) for f, _ in items[i:i + bs]])
            P.append(torch.softmax(m(x), 1)[:, 1].numpy())
    p = np.concatenate(P) if P else np.zeros(0)
    y = np.array([y for _, y in items])
    return p, y

def report(name, p, y, thr=0.5):
    pred = (p > thr).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    print(f"{name}: n={len(y)} dogruluk={(pred == y).mean():.4f}  yaysiz kacan={fn}/{tp + fn}  yanlis alarm={fp}/{fp + tn}", flush=True)

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    out = ROOT + "/runs/" + os.environ.get("CLS_RUN", "cls"); os.makedirs(out, exist_ok=True)
    tr, va, extra = load_rows()
    ew = float(os.environ.get("CLS_EXTRA_W", "5"))
    print("train", len(tr), "ek", len(extra), "val", len(va), flush=True)
    ys = np.array([y for _, y in tr]); wcls = 1.0 / np.bincount(ys)
    ye = np.array([y for _, y in extra], int)
    w = [wcls[y] for y in ys] + [wcls[y] * ew for y in ye]
    tr = tr + extra
    sampler = WeightedRandomSampler(w, len(tr), replacement=True)
    dl = DataLoader(DS(tr, True), batch_size=48, sampler=sampler, num_workers=3, persistent_workers=True)
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(dl))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = -1
    for ep in range(epochs):
        m.train(); tl = 0
        for x, y in dl:
            opt.zero_grad(); l = lossf(m(x), y); l.backward(); opt.step(); sched.step(); tl += l.item()
        p, y = evaluate(m, va); acc = ((p > 0.5) == y).mean()
        print(f"ep {ep} loss {tl / len(dl):.4f} val_acc {acc:.4f}", flush=True)
        if acc >= best: best = acc; torch.save(m.state_dict(), out + "/best.pt")
    m.load_state_dict(torch.load(out + "/best.pt")); m.eval()
    p, y = evaluate(m, va); report("val", p, y)
    torch.onnx.export(m, torch.zeros(1, 3, IN, IN), out + "/kontak_cls.onnx", input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
    print("onnx yazildi", flush=True)
