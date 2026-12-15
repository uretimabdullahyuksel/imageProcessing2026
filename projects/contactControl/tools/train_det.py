from ultralytics import YOLO
import os
root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
m = YOLO(root + "/models/yolo26n.pt")
m.train(data=root + "/dataset/det_rf/data.yaml", imgsz=640, epochs=40, batch=16, workers=4, device="cpu",
        degrees=180, fliplr=0.5, flipud=0.5, hsv_v=0.5, hsv_s=0.5, scale=0.3, mosaic=1.0, close_mosaic=5,
        project=root + "/runs", name="det", exist_ok=True, patience=15, plots=True, verbose=False)
