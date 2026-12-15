"""Hazir OCR (RapidOCR / PaddleOCR ONNX) testi: her goruntudeki okunan satirlari yazar."""
import sys, glob, time
from pathlib import Path
from rapidocr import RapidOCR

root = Path(sys.argv[1] if len(sys.argv) > 1 else "images")
engine = RapidOCR()
for f in sorted(root.rglob("*.jpg")):
    t = time.time()
    r = engine(str(f))
    dt = time.time() - t
    print(f"\n=== {f}  ({dt:.1f}s)")
    if r.txts is None:
        print("  (hic yazi bulunamadi)")
        continue
    for txt, sc in zip(r.txts, r.scores):
        print(f"  {sc:.2f}  {txt}")
