"""C# ContactInspector'in birebir Python karsiligi (ONNX modelleriyle). Test ve degerlendirme icin."""
import os, sys, math, cv2, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
from common import imread

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DET_SIZE, DET_SPAN, DET_CONF = 640, 1.10, 0.35
CLS_CROP, CLS_IN, CLS_SPAN = 224, 224, 0.55
WORK_R = 360.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
THR = 0.4
CONTACT_RATIO = 0.72
RNORM = os.environ.get("RNORM", "1") == "1"
LOCATE = os.environ.get("LOCATE", "1") == "1"
ALL_SCALE = float(os.environ.get("ALL_SCALE", "1.15"))   # tum goruntu taramasinda R0 carpani (buyuk = kucuk goruntu, az karo)
ALL_ROT = tuple(int(v) for v in os.environ.get("ALL_ROT", "2"))
NCONT = int(os.environ.get("NCONT", "4"))   # dedektor basina kontak sayisi (40xx: 4, 3 kontakli tip: 3)

def layout_radius(h, w, rows, cols):
    a, b = (rows, cols) if h >= w else (cols, rows)
    cell = min(h / a, w / b)
    return (cell * 0.18, cell * 0.65) if rows * cols == 1 else (cell * 0.36, cell * 0.52)

def find_detectors(img, rows, cols, count, rmin=None, rmax=None):
    if rmin is None: rmin, rmax = layout_radius(img.shape[0], img.shape[1], rows, cols)
    s = 1000.0 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, rmin * s * 0.5, param1=80, param2=25, minRadius=int(rmin * s), maxRadius=int(rmax * s))
    keep = []
    if cs is not None:
        for x, y, r in cs[0]:
            if all(math.hypot(x - kx, y - ky) > 1.4 * max(r, kr) for kx, ky, kr in keep): keep.append((x, y, r))
            if len(keep) == count: break
    return [(x / s, y / s, r / s) for x, y, r in keep]

def canonical_crop(img, rc, pt, R):
    th = math.atan2(pt[1] - rc[1], pt[0] - rc[0])
    u = np.array([math.cos(th), math.sin(th)]); t = np.array([-math.sin(th), math.cos(th)])
    k = CLS_SPAN * R / CLS_CROP
    A = np.c_[u * k, t * k]; b = np.array(pt) - A @ np.array([CLS_CROP / 2, CLS_CROP / 2])
    fl = cv2.INTER_AREA if k > 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(img, np.c_[A, b].astype(np.float32), (CLS_CROP, CLS_CROP), flags=fl | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))

class Inspector:
    def __init__(self, det=ROOT + "/models/kontak_det.onnx", cls=ROOT + "/models/kontak_cls.onnx"):
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        self.det = ort.InferenceSession(det, so, providers=["CPUExecutionProvider"])
        self.cls = ort.InferenceSession(cls, so, providers=["CPUExecutionProvider"])

    def run_det(self, sq):
        x = (sq[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.det.run(None, {self.det.get_inputs()[0].name: x})[0]
        boxes = []
        if out.shape[-1] == 6:
            for x1, y1, x2, y2, c, k in out[0]:
                if c >= DET_CONF: boxes.append((x1, y1, x2, y2, float(c), int(k)))
        else:
            o = out[0]; nc = o.shape[0] - 4
            sc = o[4:]; best = sc.argmax(0); conf = sc.max(0)
            idx = np.where(conf >= DET_CONF)[0]
            raw = [(o[0, a] - o[2, a] / 2, o[1, a] - o[3, a] / 2, o[0, a] + o[2, a] / 2, o[1, a] + o[3, a] / 2, float(conf[a]), int(best[a])) for a in idx]
            raw.sort(key=lambda b: -b[4])
            for b in raw:
                if all(k[5] != b[5] or iou(k, b) < 0.5 for k in boxes): boxes.append(b)
        return boxes

    def run_det_rot(self, sq, ks=(1, 2, 3)):
        """0/90/180/270 derece dondurup arar, kutulari orijinal yone cevirir (C# RunDetectorRotated ile ayni)."""
        allb = list(self.run_det(sq)); m = DET_SIZE - 1
        for k in ks:
            for b in self.run_det(np.ascontiguousarray(np.rot90(sq, k))):
                x1, y1, x2, y2 = b[:4]
                for _ in range(k): x1, y1, x2, y2 = m - y2, x1, m - y1, x2
                allb.append((x1, y1, x2, y2, b[4], b[5]))
        return allb

    def run_cls(self, crops):
        x = np.stack([((cv2.resize(c, (CLS_IN, CLS_IN), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for c in crops]).astype(np.float32)
        lg = self.cls.run(None, {self.cls.get_inputs()[0].name: x})[0]
        e = np.exp(lg - lg.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]

    def inspect_detector(self, img, c, orig=None, sc=1.0, window=False, given=(), others=None):
        """img: calisma olcegi (kontak bulma); orig: orijinal resim (siniflandirici kesiti), sc = img/orig olcegi."""
        if orig is None: orig = img
        x, y, r = c
        half = r * DET_SPAN; s = DET_SIZE / (2 * half); x0, y0 = x - half, y - half
        M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
        sq = cv2.warpAffine(img, M, (DET_SIZE, DET_SIZE), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
        boxes = self.run_det_rot(sq)
        if NCONT == 3: boxes = drop_red(sq, boxes)
        for g in given:   # tum goruntu taramasinda bu dedektore baglanan kontaklar (calisma olceginde x1,y1,x2,y2,conf)
            boxes.append(((g[0] - x0) * s, (g[1] - y0) * s, (g[2] - x0) * s, (g[3] - y0) * s, g[4], 0))
        cons = []
        for b in sorted([b for b in boxes if b[5] == 0], key=lambda b: -b[4]):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(math.hypot(cx - (k[0] + k[2]) / 2, cy - (k[1] + k[3]) / 2) < 0.15 * DET_SIZE / (2 * DET_SPAN) for k in cons): continue
            cons.append(b)
            if len(cons) == 6: break
        # merkeze uzaklik digerlerinin ortancasinin 0.70'inden kucukse kontak degil (40xx kirmizi parca) - C# ile ayni
        if len(cons) >= 3:
            c0 = DET_SIZE / 2; dist = [math.hypot((k[0] + k[2]) / 2 - c0, (k[1] + k[3]) / 2 - c0) for k in cons]
            cons = [k for i, k in enumerate(cons) if dist[i] >= 0.70 * float(np.median([v for j, v in enumerate(dist) if j != i]))]
        if window:   # beklenen halkadan (0.72R) cok uzak/yakin kutular komsu dedektorun kontagidir
            c0 = DET_SIZE / 2; rexp = CONTACT_RATIO * r * s
            cons = [k for k in cons if 0.7 * rexp <= math.hypot((k[0] + k[2]) / 2 - c0, (k[1] + k[3]) / 2 - c0) <= 1.25 * rexp]
        if others is not None:   # her kontak, merkezine yaricapa oranla en yakin dedektore ait (sik dizili 40xx: komsunun kontagi) - C# ile ayni
            def owned(k):
                px, py = ((k[0] + k[2]) / 2) / s + x0, ((k[1] + k[3]) / 2) / s + y0
                own = math.hypot(px - x, py - y) / r
                return all(math.hypot(px - ox, py - oy) / orr >= own for ox, oy, orr in others)
            cons = [k for k in cons if owned(k)]
        if NCONT == 3 and len(cons) > 3: cons = fit_40xx(cons)
        cons = cons[:4]   # 3 kontakli tipte de 4'e kadar aranir: fazladan takilmis kontak "FAZLA KONTAK" (C# MaxContacts)
        conn = sorted([b for b in boxes if b[5] == 1], key=lambda b: -b[4])
        contacts = []
        for b in cons:
            cx, cy = ((b[0] + b[2]) / 2) / s + x0, ((b[1] + b[3]) / 2) / s + y0
            contacts.append(dict(center=(cx, cy), box=(b[0] / s + x0, b[1] / s + y0, b[2] / s + x0, b[3] / s + y0), conf=b[4]))
        if contacts:
            rc = r   # kesit olcegi: kontaklarin merkeze ortanca uzakligindan (egitimde 0.72R); daire yanlis cikinca da dogru olcek
            if RNORM and len(contacts) >= 2:
                rc = float(np.median([math.hypot(k["center"][0] - x, k["center"][1] - y) for k in contacts])) / CONTACT_RATIO
            crops = [canonical_crop(orig, (x / sc, y / sc), (k["center"][0] / sc, k["center"][1] / sc), rc / sc) for k in contacts]
            p = self.run_cls(crops)
            for k, pi, cr in zip(contacts, p, crops): k["p"] = float(pi); k["crop"] = cr
        ref = -math.pi / 2; d = dict(center=(x, y), r=r, contacts=contacts, connector=None)
        if conn:
            b = conn[0]; ccx, ccy = ((b[0] + b[2]) / 2) / s + x0, ((b[1] + b[3]) / 2) / s + y0
            ref = math.atan2(ccy - y, ccx - x); d["connector"] = (ccx, ccy)
        for k in contacts:
            k["rel"] = (math.atan2(k["center"][1] - y, k["center"][0] - x) - ref) % (2 * math.pi)
        for i, k in enumerate(sorted(contacts, key=lambda k: k["rel"])): k["num"] = i + 1
        d["complete"] = len(contacts) >= NCONT
        d["extra"] = len(contacts) > NCONT
        d["ok"] = len(contacts) == NCONT and all(k["p"] < THR for k in contacts)
        return d

    def all_contacts(self, work, R0, skip=()):
        """Butun goruntude kontak arama: dedektor yaricapi R0 egitimdeki olcege (DET_SIZE/2/DET_SPAN) gelecek sekilde
        kucultup/buyutup 640'lik yari ortusen karolarla. Doner: [(cx, cy, conf, w, h)] calisma olceginde."""
        t = (DET_SIZE / (2 * DET_SPAN)) / R0
        big = cv2.resize(work, None, fx=t, fy=t, interpolation=cv2.INTER_AREA if t < 1 else cv2.INTER_LINEAR)
        H, W = big.shape[:2]; st = int(DET_SIZE * 0.5)
        xs = list(range(0, max(1, W - DET_SIZE) + 1, st)); ys = list(range(0, max(1, H - DET_SIZE) + 1, st))
        if xs[-1] + DET_SIZE < W: xs.append(W - DET_SIZE)
        if ys[-1] + DET_SIZE < H: ys.append(H - DET_SIZE)
        pts = []
        def covered(px, py):   # calisma olceginde nokta, tam bulunmus dedektor alaninda mi
            return any((px - cx) ** 2 + (py - cy) ** 2 < rr * rr for cx, cy, rr in skip)
        def span(v, vs):   # yari ortusmede her nokta bir karenin orta yarisina duser; kenar karelerde kenara kadar
            a = 0 if v == vs[0] else DET_SIZE * 0.25; b = DET_SIZE - 1 if v == vs[-1] else DET_SIZE * 0.75
            return np.linspace(a, b, 5)
        for y0 in ys:
            for x0 in xs:
                if skip and all(covered((x0 + gx) / t, (y0 + gy) / t) for gx in span(x0, xs) for gy in span(y0, ys)): continue
                tile = np.zeros((DET_SIZE, DET_SIZE, 3), np.uint8); part = big[max(0, y0):y0 + DET_SIZE, max(0, x0):x0 + DET_SIZE]
                tile[:part.shape[0], :part.shape[1]] = part
                tb = self.run_det_rot(tile, ALL_ROT)
                if NCONT == 3: tb = drop_red(tile, tb)
                for b in tb:
                    if b[5] != 0: continue
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    pts.append(((cx + x0) / t, (cy + y0) / t, b[4], (b[2] - b[0]) / t, (b[3] - b[1]) / t))
        pts.sort(key=lambda p: -p[2]); keep = []
        for p in pts:
            if covered(p[0], p[1]): continue   # tam bulunmus dedektorun kontagi
            if all(math.hypot(p[0] - k[0], p[1] - k[1]) > 0.15 * R0 for k in keep): keep.append(p)
        return keep

    @staticmethod
    def support(P, C, A, used, c, rho):
        """c merkezli, rho yaricapli dedektore uyan kontaklar: halkaya yakin, kutu yonu teget (yatay kutu ust/altta,
        dikey kutu sag/solda), her 60 derecelik dilimde en fazla bir. Doner: (indeksler, skor)"""
        dx, dy = P[:, 0] - c[0], P[:, 1] - c[1]; d = np.hypot(dx, dy)
        ok = (np.abs(d - rho) < 0.18 * rho) & ~used
        th = np.arctan2(dy, dx); cs, sn = np.abs(np.cos(th)), np.abs(np.sin(th))
        ok &= ~((A > 1.3) & (sn < 0.55)) & ~((A < 0.77) & (cs < 0.55))
        idx = [i for i in np.argsort(-C) if ok[i]]; sel = []
        for i in idx:
            if all(abs((th[i] - th[j] + math.pi) % (2 * math.pi) - math.pi) > math.pi / 3 for j in sel): sel.append(i)
        sel = sel[:NCONT]
        if len(sel) >= 3:   # kontaklar ~360/N derece aralikli (4 kontak: bosluklar 50-130, eksik kontak icin bir bosluk <= 200)
            nom = 360.0 / NCONT
            g = np.sort(th[sel]); gaps = np.degrees(np.diff(np.r_[g, g[0] + 2 * math.pi]))
            big = gaps[gaps > 1.45 * nom]
            if (gaps < 0.55 * nom).any() or len(big) > (NCONT - len(sel)) or (big > 2.2 * nom).any(): return [], 0.0
        return sel, float(sum(C[i] for i in sel))

    def locate(self, work, rims, count, skip=()):
        """Dedektor merkezlerini kontaklardan bul (Hough dairesi sik dizili siyah dedektorlerde kayabiliyor):
        her kontak merkezden rho uzakliktaki halkaya oy verir; aday tepeler kontak destegiyle (halka + teget yon) puanlanir,
        acgozlu secimde her kontak tek dedektore ait. rho taranir. Doner: [(x, y, R)], R = rho_i / CONTACT_RATIO;
        kontaktan bulunamayan yerler icin Hough dairesi."""
        if not rims or count < 2: return []
        R0 = float(np.median([r for _, _, r in rims]))
        pts = self.all_contacts(work, R0 * ALL_SCALE, skip)
        if len(pts) < 3: return []
        P = np.array([(p[0], p[1]) for p in pts]); C = np.array([p[2] for p in pts]); A = np.array([p[3] / max(1e-3, p[4]) for p in pts])
        W_ = np.array([p[3] for p in pts]); H_ = np.array([p[4] for p in pts])
        q = max(1.0, R0 / 50.0)
        H, W = int(work.shape[0] / q) + 2, int(work.shape[1] / q) + 2
        best = None
        for f in np.arange(0.55, 1.10, 0.03):
            rho = f * R0; acc = np.zeros((H, W), np.float32); th = max(1, int(round(0.08 * rho / q)))
            for (x, y), c in zip(P, C):
                one = np.zeros((H, W), np.uint8); cv2.circle(one, (int(x / q), int(y / q)), int(rho / q), 1, th); acc += one * c
            acc = cv2.GaussianBlur(acc, (0, 0), 1.0)
            cands = []; a = acc.copy(); sup = max(2, int(0.35 * rho / q))
            for _ in range(count * 4):
                yx = np.unravel_index(np.argmax(a), a.shape)
                if a[yx] < 1.2: break
                cands.append((yx[1] * q, yx[0] * q)); cv2.circle(a, (yx[1], yx[0]), sup, 0, -1)
            used = np.zeros(len(P), bool); chosen = []; total = 0.0
            while len(chosen) < count:
                bestc = None
                for c in cands:
                    if any(math.hypot(c[0] - o[0], c[1] - o[1]) < 2.0 * rho for o, _ in chosen): continue
                    sel, sc = self.support(P, C, A, used, c, rho)
                    if len(sel) >= 3 and (bestc is None or sc > bestc[2]): bestc = (c, sel, sc)
                if bestc is None: break
                chosen.append((bestc[0], bestc[1])); used[bestc[1]] = True; total += bestc[2]
            if best is None or total > best[0]: best = (total, rho, chosen)
        _, rho, chosen = best
        out = []
        for (x, y), sel in chosen:
            idx = np.array(sel)
            A_ = np.c_[2 * P[idx, 0], 2 * P[idx, 1], np.ones(len(idx))]; bb = (P[idx] ** 2).sum(1)
            cx, cy, c0 = np.linalg.lstsq(A_, bb, rcond=None)[0]; r = math.sqrt(max(1e-6, c0 + cx * cx + cy * cy))
            if math.hypot(cx - x, cy - y) > 0.3 * rho or abs(r - rho) > 0.25 * rho: cx, cy, r = x, y, rho
            out.append((float(cx), float(cy), float(r) / CONTACT_RATIO,
                        [(P[i, 0] - W_[i] / 2, P[i, 1] - H_[i] / 2, P[i, 0] + W_[i] / 2, P[i, 1] + H_[i] / 2, C[i]) for i in sel]))
        return out

    def inspect(self, img, rows, cols, rmin=None, rmax=None):
        rims = find_detectors(img, rows, cols, rows * cols, rmin, rmax)
        scale = 1.0
        if rims:
            med = sorted(r for _, _, r in rims)[len(rims) // 2]
            if med > WORK_R * 1.15: scale = WORK_R / med
        work = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
        rims = [(x * scale, y * scale, r * scale) for x, y, r in rims]
        n = rows * cols
        dets = [self.inspect_detector(work, c, img, scale, others=rims if NCONT < 4 else None) for c in rims]
        if LOCATE and n > 1 and rims and (len(dets) < n or any(len(d["contacts"]) < NCONT for d in dets)):
            dets = self.merge_located(work, img, scale, rims, dets, n)
        return dets, scale, work

    def merge_located(self, work, img, scale, rims, dets, n):
        """Hough ile 4 kontagi tam bulunan dedektorler aynen kalir; eksik/bulunamayan yerler icin kontaktan bulunan
        merkezler denenir (halka penceresiyle), cakismayan ve daha cok kontak bulan sonuc alinir."""
        good = [d for d in dets if len(d["contacts"]) >= NCONT]
        far = lambda a, others: all(math.hypot(a["center"][0] - o["center"][0], a["center"][1] - o["center"][1]) > 0.9 * CONTACT_RATIO * (a["r"] + o["r"]) for o in others)
        # tam bulunmus dedektorlerin alani (kontak halkasinin 1.3 kati) taranmaz, kontaklari oylamaya girmez
        skip = [(d["center"][0], d["center"][1], 1.3 * float(np.median([math.hypot(k["center"][0] - d["center"][0], k["center"][1] - d["center"][1]) for k in d["contacts"]]))) for d in good]
        alt = [self.inspect_detector(work, (x, y, r), img, scale, window=True, given=g) for x, y, r, g in self.locate(work, rims, n - len(good), skip)]
        out = list(good)
        for d in sorted(alt + [d for d in dets if len(d["contacts"]) < NCONT], key=lambda d: -len(d["contacts"])):
            if len(out) >= n: break
            if far(d, out): out.append(d)
        return out

def drop_red(sq, boxes, frac=0.03):
    """40xx'in kirmizi parcasi kontak sanilabiliyor: kutudaki doygun kirmizi piksel orani > %3 ise kontak degil
    (2026-12-15: gercek kontaklar < %2, kirmizi parca kutulari %5-30; parlak isikta %4.8 olani var). C# DropRed ile ayni."""
    hsv = cv2.cvtColor(sq, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 1] > 100) & ((hsv[:, :, 0] < 10) | (hsv[:, :, 0] > 170)))
    out = []
    for b in boxes:
        if b[5] == 0:
            x1, y1, x2, y2 = [int(max(0, min(DET_SIZE - 1, v))) for v in b[:4]]
            if x2 > x1 and y2 > y1 and red[y1:y2, x1:x2].mean() > frac: continue
        out.append(b)
    return out

def fit_40xx(cands):
    """40xx: 90 derece aralikli 4 yuvanin 3'u kullanilir. 4'u kare duzen kuruyorsa (ortak merkeze esit uzak, aralar 60-120)
    gercek fazla kontak, kalir; yoksa 90 derece duzenine uyan (iki komsu + bir karsi) en guvenli 3'lu; o da yoksa ilk 3.
    Merkez kontaklardan bulunur. C# Fit40xx ile ayni. cands guvene gore sirali kutular (x1,y1,x2,y2,conf,cls)."""
    from itertools import combinations
    c = cands[:6]; P = [((k[0] + k[2]) / 2, (k[1] + k[3]) / 2) for k in c]
    def square(ix):
        mx = sum(P[i][0] for i in ix) / 4; my = sum(P[i][1] for i in ix) / 4
        ds = [math.hypot(P[i][0] - mx, P[i][1] - my) for i in ix]; md = sum(ds) / 4
        if md <= 0 or any(abs(v / md - 1) > 0.2 for v in ds): return False
        th = sorted(math.degrees(math.atan2(P[i][1] - my, P[i][0] - mx)) for i in ix)
        gaps = [th[1] - th[0], th[2] - th[1], th[3] - th[2], th[0] + 360 - th[3]]
        return all(60 <= g <= 120 for g in gaps)
    def tri90(ix):
        best, bi, bj = max((math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1]), i, j) for i, j in combinations(ix, 2))
        k = [i for i in ix if i not in (bi, bj)][0]
        mx, my = (P[bi][0] + P[bj][0]) / 2, (P[bi][1] + P[bj][1]) / 2
        if best <= 0 or abs(math.hypot(P[k][0] - mx, P[k][1] - my) / (best / 2) - 1) > 0.2: return False
        a = math.hypot(P[k][0] - P[bi][0], P[k][1] - P[bi][1]); b = math.hypot(P[k][0] - P[bj][0], P[k][1] - P[bj][1])
        return abs(a - b) / ((a + b) / 2) < 0.25
    conf = lambda ix: sum(c[i][4] for i in ix)
    pick = lambda ix: sorted([c[i] for i in ix], key=lambda b: -b[4])
    if len(c) >= 4:
        sq = [ix for ix in combinations(range(len(c)), 4) if square(ix)]
        if sq: return pick(max(sq, key=conf))
    tr = [ix for ix in combinations(range(len(c)), 3) if tri90(ix)]
    return pick(max(tr, key=conf)) if tr else c[:3]

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

def draw(work, dets):
    vis = work.copy(); lw = max(2, int(work.shape[1] / 900))
    for d in dets:
        col = (60, 180, 40) if d["ok"] else (30, 30, 230)
        cv2.circle(vis, tuple(int(v) for v in d["center"]), int(d["r"]), col, lw * 2)
        for k in d["contacts"]:
            x1, y1, x2, y2 = [int(v) for v in k["box"]]
            c2 = (30, 30, 230) if k["p"] >= THR else (60, 180, 40)
            cv2.rectangle(vis, (x1, y1), (x2, y2), c2, lw)
            cv2.putText(vis, f"K{k['num']} {k['p']:.2f}", (x1, y1 - 4), 0, 0.5 * lw / 2, c2, max(1, lw // 2))
        if d["connector"]: cv2.circle(vis, tuple(int(v) for v in d["connector"]), 8, (255, 128, 0), -1)
    return vis
