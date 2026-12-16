"""Yaysiz kontak isaretleme araci (tkinter).

Kullanim:  python tools/label_clicks.py "doc/3 kontak/yaysız"

  Sol tik      : yaysiz kontagin uzerine tikla (kirmizi daire cikar)
  Sag tik      : en yakin isareti sil
  Bosluk/Enter : sonraki fotograf (isaretsiz gecilen fotograf = hepsi yayli)
  Backspace    : onceki fotograf
  Z            : bu fotograftaki tum isaretleri sil
  Esc          : cikis (her degisiklik aninda kaydedilir)

Sonuc: klasorun icinde etiket.json  ->  {"dosya.jpg": [[x, y], ...], ...}
Koordinatlar orijinal fotograf pikselleridir. Listede olan dosya "bakildi" demektir.
"""
import base64
import json
import os
import sys
import tkinter as tk

import cv2
import numpy as np

folder = sys.argv[1] if len(sys.argv) > 1 else "doc/3 kontak/yaysız"
out = os.path.join(folder, "etiket.json")
files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
labels = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}

root = tk.Tk()
root.title("Yaysiz isaretle")
SCREEN_H = root.winfo_screenheight() - 110
idx = next((i for i, f in enumerate(files) if f not in labels), 0)
st = {"s": 1.0, "photo": None}

info = tk.Label(root, font=("Segoe UI", 11), anchor="w")
info.pack(fill="x")
cv = tk.Canvas(root, highlightthickness=0, cursor="crosshair")
cv.pack()


def save():
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(labels, fh, ensure_ascii=False, indent=1)


def load():
    im = cv2.imdecode(np.fromfile(os.path.join(folder, files[idx]), np.uint8), cv2.IMREAD_COLOR)
    s = SCREEN_H / im.shape[0]
    small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    st["s"] = s
    st["photo"] = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", small)[1].tobytes()))
    cv.config(width=small.shape[1], height=small.shape[0])
    labels.setdefault(files[idx], [])
    save()
    draw()


def draw():
    cv.delete("all")
    cv.create_image(0, 0, anchor="nw", image=st["photo"])
    s = st["s"]
    for n, (x, y) in enumerate(labels[files[idx]], 1):
        cx, cy = x * s, y * s
        cv.create_oval(cx - 14, cy - 14, cx + 14, cy + 14, outline="red", width=3)
        cv.create_text(cx + 22, cy - 14, text=str(n), fill="red", font=("Segoe UI", 12, "bold"))
    done = sum(1 for f in files if f in labels)
    info.config(text=f"  {idx + 1}/{len(files)}   {files[idx]}   yaysiz: {len(labels[files[idx]])}"
                     f"   bakilan: {done}/{len(files)}      [sol tik: isaretle | sag tik: sil | "
                     f"bosluk: sonraki | backspace: onceki | Z: temizle]")


def click(e):
    s = st["s"]
    labels[files[idx]].append([round(e.x / s), round(e.y / s)])
    save()
    draw()


def rclick(e):
    pts = labels[files[idx]]
    if pts:
        s = st["s"]
        d = [(px * s - e.x) ** 2 + (py * s - e.y) ** 2 for px, py in pts]
        pts.pop(int(np.argmin(d)))
        save()
        draw()


def go(step):
    global idx
    j = idx + step
    if 0 <= j < len(files):
        idx = j
        load()


def clear(_):
    labels[files[idx]] = []
    save()
    draw()


cv.bind("<Button-1>", click)
cv.bind("<Button-3>", rclick)
root.bind("<space>", lambda e: go(1))
root.bind("<Return>", lambda e: go(1))
root.bind("<BackSpace>", lambda e: go(-1))
root.bind("<z>", clear)
root.bind("<Z>", clear)
root.bind("<Escape>", lambda e: root.destroy())
load()
root.mainloop()
print(f"Kaydedildi: {out}  ({sum(1 for f in files if f in labels)}/{len(files)} fotograf)")
