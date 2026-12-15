"""contactControl ortak fonksiyonlar: resim okuma, dedektor bulma, kutupsal acilim, kontak kesme."""
import cv2, numpy as np

def imread(path, reduce=1):
    flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[reduce]
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)

def layout_radius(shape, rows, cols):
    """Satir x sutun dizilime gore beklenen yaricap araligi (piksel)."""
    h, w = shape[:2]
    a, b = (rows, cols) if h >= w else (cols, rows)   # uzun kenar = satirlar
    cell = min(h / a, w / b)
    return cell * 0.36, cell * 0.52

def find_detectors(img, rmin, rmax, count, work=1000):
    """Beyaz dedektor halkalarini bulur. Donus: [(cx, cy, r)] orijinal piksellerde, en guclu 'count' tanesi."""
    h, w = img.shape[:2]
    s = work / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rmin * s * 0.5, param1=80, param2=25,
                          minRadius=int(rmin * s), maxRadius=int(rmax * s))
    if cs is None:
        return []
    keep = []
    for x, y, r in cs[0]:  # oy sirasina gore geliyor
        if all(np.hypot(x - kx, y - ky) > 1.4 * max(r, kr) for kx, ky, kr in keep):
            keep.append((x, y, r))
        if len(keep) == count:
            break
    keep = [(x / s, y / s, r / s) for x, y, r in keep]
    keep.sort(key=lambda c: (round(c[1] / (2 * rmax)), c[0]))  # satir satir
    return keep

def refine_base(img, det, lo=0.70, hi=0.97):
    """Dis halka icindeki siyah taban dairesini bulur (merkez kaymasi icin). Donus (cx, cy, r)."""
    cx, cy, R = det
    x0, y0 = int(max(cx - R * 1.05, 0)), int(max(cy - R * 1.05, 0))
    crop = img[y0:int(cy + R * 1.05), x0:int(cx + R * 1.05)]
    s = 400.0 / max(crop.shape[:2])
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.0, minDist=5, param1=80, param2=20,
                          minRadius=int(R * lo * s), maxRadius=int(R * hi * s))
    if cs is None:
        return det
    ccx, ccy = (cx - x0) * s, (cy - y0) * s
    best = None
    for x, y, r in cs[0][:15]:
        if np.hypot(x - ccx, y - ccy) < 0.15 * R * s:
            best = (x, y, r); break
    if best is None:
        return det
    x, y, r = best
    return (x / s + x0, y / s + y0, r / s)

POLAR_W = 1440   # aci ornek sayisi (0.25 derece)
POLAR_H = 320    # yaricap ornek sayisi (0..R)

POLAR_RMAX = 1.10  # acilim taban yaricapinin 1.1 katina kadar

def polar(img, base):
    """Taban dairesini kutupsal acar: satir = aci (0..360), sutun = yaricap (0..1.1R)."""
    cx, cy, r = base
    return cv2.warpPolar(img, (POLAR_H, POLAR_W), (cx, cy), r * POLAR_RMAX, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)

def rcol(f):
    """yaricap orani -> kutupsal sutun"""
    return int(round(POLAR_H * f / POLAR_RMAX))


def fit_circle(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c[0], c[1], np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)

def refine_by_dark(img, rim, work=400):
    """Dis halka icindeki siyah taban diskini maskeler, dis bukey zarfina daire oturtur."""
    cx, cy, R = rim
    x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0))
    crop = img[y0:int(cy + R), x0:int(cx + R)]
    s = work / max(crop.shape[:2])
    sm = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    # karanlik esigi: halka ici piksellerin otsu esigi
    mask_in = np.zeros(v.shape, np.uint8)
    cv2.circle(mask_in, (int((cx - x0) * s), int((cy - y0) * s)), int(R * s * 0.98), 255, -1)
    t, _ = cv2.threshold(v[mask_in > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((v < t) & (mask_in > 0)).astype(np.uint8) * 255
    k = max(3, int(R * s * 0.08)) | 1
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        return rim
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2).astype(np.float64)
    # zarf noktalarini yogunlastir ve daire oturt (aykiri at)
    pts = np.vstack([np.linspace(hull[i], hull[(i + 1) % len(hull)], 8, endpoint=False) for i in range(len(hull))])
    for _ in range(3):
        fx, fy, fr = fit_circle(pts)
        res = np.hypot(pts[:, 0] - fx, pts[:, 1] - fy) - fr
        pts = pts[res > -max(3 * np.median(np.abs(res)), 1.5)]  # ice kacan (duz kesilmis) noktalar
    fx, fy, fr = fit_circle(pts)
    return fx / s + x0, fy / s + y0, fr / s

def detector_base(img, det):
    return refine_by_dark(img, det)

def metal_profile(p):
    """Kutupsal acilimda her aci satiri icin kontak metali skoru."""
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    a, b = int(POLAR_H * 0.66), int(POLAR_H * 0.90)
    v = hsv[:, a:b, 2].astype(np.float32); s = hsv[:, a:b, 1].astype(np.float32)
    metal = ((v > 110) & (s < 70)).mean(axis=1)
    k = POLAR_W // 72  # 5 derece
    ext = np.r_[metal[-k:], metal, metal[:k]]
    return np.convolve(ext, np.ones(k) / k, mode="same")[k:-k]

def contact_angles(p, n=4, min_sep_deg=55):
    prof = metal_profile(p)
    order = np.argsort(prof)[::-1]
    sep = POLAR_W * min_sep_deg / 360
    picks = []
    for i in order:
        if all(min(abs(i - j), POLAR_W - abs(i - j)) > sep for j in picks):
            picks.append(int(i))
        if len(picks) == n:
            break
    # kontagin acisal merkezi: tepe etrafinda esik ustu bolgenin ortasi
    out = []
    for i in picks:
        thr = prof[i] * 0.5
        lo = i
        while prof[(lo - 1) % POLAR_W] > thr and (i - lo) < sep / 2: lo -= 1
        hi = i
        while prof[(hi + 1) % POLAR_W] > thr and (hi - i) < sep / 2: hi += 1
        out.append(((lo + hi) / 2 % POLAR_W, prof[i]))
    return sorted(out)

CROP_DEG = 40      # kesit acisal genisligi
CROP_R0, CROP_R1 = 0.50, 1.00

def contact_crop(p, center_row):
    half = int(POLAR_W * CROP_DEG / 360 / 2)
    rows = (np.arange(-half, half) + int(round(center_row))) % POLAR_W
    return p[rows, int(POLAR_H * CROP_R0):int(POLAR_H * CROP_R1)]

def analyze_image(img, rows, cols, count=None):
    """Bir resimdeki tum dedektorler icin: [(base, [(aci_satiri, skor, kesit)])]"""
    rmin, rmax = layout_radius(img.shape, rows, cols)
    out = []
    for d in find_detectors(img, rmin, rmax, count or rows * cols):
        b = detector_base(img, d)
        p = polar(img, b)
        cs = [(a, s, crop_contact(p, a)) for a, s in find_contacts4(p)]
        out.append((b, cs))
    return out


import os
TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "contact_template.png")
T_DEG = 26            # sablon acisal genisligi
T_R0, T_R1 = 0.58, 0.97

def polar_gray(p):
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3, 3), 0)

def match_contacts(p, tmpl, n=4, min_sep_deg=55, rshift=0.06):
    """Kutupsal goruntude sablonla kontaklari bulur. Donus: [(aci_satiri, skor)] aciya gore sirali."""
    g = polar_gray(p)
    th = tmpl.shape[0]
    a, b = int(POLAR_H * (T_R0 - rshift)), int(POLAR_H * (T_R1 + rshift))
    band = g[:, a:min(b, POLAR_H)]
    band = np.vstack([band[-th:], band, band[:th]])        # aci sarmalama
    res = cv2.matchTemplate(band, tmpl, cv2.TM_CCOEFF_NORMED)
    prof = res.max(axis=1)[th - th // 2: th - th // 2 + POLAR_W] if False else None
    best = res.max(axis=1)                                   # her aci icin en iyi radyal kayma
    # res satiri i -> sablon ust kenari band satiri i -> merkez aci (i + th/2 - th)
    centers = (np.arange(len(best)) + th / 2 - th) % POLAR_W
    prof = np.full(POLAR_W, -1.0)
    for c, v in zip(centers.astype(int), best):
        prof[c] = max(prof[c], v)
    sep = POLAR_W * min_sep_deg / 360
    picks = []
    for i in np.argsort(prof)[::-1]:
        if all(min(abs(i - j), POLAR_W - abs(i - j)) > sep for j, _ in picks):
            picks.append((int(i), float(prof[i])))
        if len(picks) == n:
            break
    return sorted(picks)

_tmpl = None
def get_template():
    global _tmpl
    if _tmpl is None and os.path.exists(TEMPLATE_PATH):
        _tmpl = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    return _tmpl

def template_window(p, row):
    half = int(POLAR_W * T_DEG / 360 / 2)
    rows = (np.arange(-half, half) + int(round(row))) % POLAR_W
    return polar_gray(p)[rows, int(POLAR_H * T_R0):int(POLAR_H * T_R1)]


def metal_mask(p, r0=0.55, r1=1.04):
    """Bagil parlaklikla kontak metali maskesi (kutupsal, tam genislik)."""
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0).astype(np.float32)
    s = hsv[:, :, 1]
    bg = np.median(v, axis=0, keepdims=True)                 # her yaricapta zemin
    m = ((v - bg) > 45) & (s < 80)
    m[:, :rcol(r0)] = False; m[:, rcol(r1):] = False
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return m

def find_contacts(p, n=4, min_sep_deg=50):
    """Kontaklari metal bilesenleri olarak bulur. Donus: [(aci_satiri, yaricap_sutunu, alan)] aciya gore."""
    m = metal_mask(p)
    # aci sarmalamasi: maskeyi uc uca ekle
    half = POLAR_W // 4
    mm = np.vstack([m[-half:], m, m[:half]])
    n_, lab, st, cen = cv2.connectedComponentsWithStats(mm)
    cands = []
    for i in range(1, n_):
        x, y, w, h, a = st[i]
        if a < 600 or h < POLAR_W * 8 / 360:  # en az 8 derece
            continue
        cy_ = (y + h / 2 - half) % POLAR_W
        cands.append((a, cy_, x + w / 2, h, w))
    cands.sort(reverse=True)
    sep = POLAR_W * min_sep_deg / 360
    picks = []
    for a, cy_, cx_, h, w in cands:
        if all(min(abs(cy_ - q[0]), POLAR_W - abs(cy_ - q[0])) > sep for q in picks):
            picks.append((cy_, cx_, a))
        if len(picks) == n:
            break
    return sorted(picks)

CROP_ROWS = 160   # aci: 40 derece
CROP_COLS = 160   # yaricap: ~0.55R

def crop_at(p, row, col):
    rows = (np.arange(-CROP_ROWS // 2, CROP_ROWS // 2) + int(round(row))) % POLAR_W
    c0 = int(round(col)) - CROP_COLS // 2
    c0 = min(max(c0, 0), POLAR_H - CROP_COLS)
    return p[rows, c0:c0 + CROP_COLS]


CROP_CENTER_R = 0.80

def mask_profile(p, r0=0.60, r1=1.02):
    m = metal_mask(p)[:, rcol(r0):rcol(r1)] > 0
    prof = m.mean(axis=1)
    k = POLAR_W // 120  # 3 derece
    ext = np.r_[prof[-k:], prof, prof[:k]]
    return np.convolve(ext, np.ones(k) / k, mode="same")[k:-k]

def _smooth(prof, deg):
    w = max(1, int(POLAR_W * deg / 360))
    ext = np.r_[prof[-w:], prof, prof[:w]]
    return np.convolve(ext, np.ones(w) / w, mode="same")[w:-w]

def find_contacts4(p, local_deg=25):
    """4 kontak ~90 derece aralikli: once ortak donme acisi (genis), sonra her kontak icin yerel ince ayar.
    Donus: [(aci_satiri, skor)]; skor = 20 derecelik penceredeki metal orani."""
    prof = mask_profile(p, 0.62, 0.92)
    q = POLAR_W // 4
    wide = _smooth(prof, 30)
    fold = wide[:q] + wide[q:2 * q] + wide[2 * q:3 * q] + wide[3 * q:]
    phi = int(np.argmax(fold))
    mid = _smooth(prof, 20)
    out, used = [], []
    L = int(POLAR_W * local_deg / 360)
    for k in range(4):
        c = phi + k * q
        idx = (np.arange(-L, L + 1) + c) % POLAR_W
        best = int(idx[int(np.argmax(mid[idx]))])
        out.append((float(best), float(mid[best])))
    return sorted(out)

def crop_contact(p, row):
    return crop_at(p, row, rcol(CROP_CENTER_R) + 0)


MIN_CONTACT_SCORE = 0.12

def inspect_detector(img, rim):
    """Bir dedektoru isler. Donus dict: base, contacts[(aci_derece, skor, kesit)], ok, neden."""
    b = detector_base(img, rim)
    ratio = b[2] / rim[2]
    res = dict(rim=rim, base=b, contacts=[], ok=False, reason="")
    if not (0.72 <= ratio <= 0.99) or np.hypot(b[0] - rim[0], b[1] - rim[1]) > 0.15 * rim[2]:
        res["reason"] = "taban bulunamadi"; return res
    p = polar(img, b)
    for a, s in find_contacts4(p):
        c = crop_contact(p, a)
        res["contacts"].append((a * 360 / POLAR_W, s, c))
    black = [float((c.max(axis=2) == 0).mean()) for _, _, c in res["contacts"]]
    if max(black) > 0.03:
        res["reason"] = "resim disina tasiyor"; return res
    if min(s for _, s, _ in res["contacts"]) < MIN_CONTACT_SCORE:
        res["reason"] = "kontak bulunamadi"; return res
    res["ok"] = True
    return res

def inspect_image(img, rows, cols, rmin=None, rmax=None):
    if rmin is None:
        rmin, rmax = layout_radius(img.shape, rows, cols)
    return [inspect_detector(img, d) for d in find_detectors(img, rmin, rmax, rows * cols)]


DET_SIZE = 640       # dedektor kesiti (YOLO girisi)
DET_SPAN = 1.10      # kesit yari genisligi = 1.10 * dis halka yaricapi

def detector_square(img, rim):
    """Dis halka merkezli kare kesit (DET_SIZE). Donus: kesit, olcek s, (x0, y0) orijinal koordinat."""
    cx, cy, R = rim
    half = R * DET_SPAN
    s = DET_SIZE / (2 * half)
    M = np.array([[s, 0, -(cx - half) * s], [0, s, -(cy - half) * s]], np.float32)
    sq = cv2.warpAffine(img, M, (DET_SIZE, DET_SIZE), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    return sq, s, (cx - half, cy - half)

def contact_polar_box(p, row, base):
    """Kutupsal metal bileseninden kontagin kartezyen sinir noktalarini doner (orijinal piksel)."""
    m = metal_mask(p, 0.58, 1.02)
    half = int(POLAR_W * 24 / 360)
    rows = (np.arange(-half, half + 1) + int(row)) % POLAR_W
    win = m[rows]
    n, lab, st, _ = cv2.connectedComponentsWithStats(win)
    if n < 2:
        return None
    # pencere merkezine en yakin buyuk bilesen
    best, bd = None, 1e9
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 300: continue
        ys, xs = np.where(lab == i)
        d = abs(ys.mean() - half)
        if d < bd: bd, best = d, (ys, xs)
    if best is None:
        return None
    ys, xs = best
    ang = (rows[ys]) * 2 * np.pi / POLAR_W
    rad = xs / POLAR_H * POLAR_RMAX * base[2]
    return np.c_[base[0] + rad * np.cos(ang), base[1] + rad * np.sin(ang)]


CLS_SIZE = 160      # siniflandirici kesit boyutu
CLS_SPAN = 0.50     # kesit kenari = 0.50 * dis halka yaricapi

def canonical_crop(img, rim_center, pt, R, size=CLS_SIZE, span=CLS_SPAN):
    """Kontak merkezi pt'de, dedektor merkezinden disa dogru = +x, artan aci (saat yonu) = +y olacak sekilde kare kesit."""
    cx, cy = rim_center
    th = np.arctan2(pt[1] - cy, pt[0] - cx)
    u = np.array([np.cos(th), np.sin(th)]); t = np.array([-np.sin(th), np.cos(th)])
    k = span * R / size        # cikis pikseli basina kaynak piksel
    # kaynak = pt + (i - size/2) * k * u + (j - size/2) * k * t   (i: sutun, j: satir)
    A = np.c_[u * k, t * k]
    b = np.array(pt) - A @ np.array([size / 2, size / 2])
    M = np.c_[A, b]            # cikis -> kaynak
    return cv2.warpAffine(img, M.astype(np.float32), (size, size), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))
