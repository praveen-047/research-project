from torch import export
from ultralytics import YOLO

# Load a pretrained segmentation model (e.g., yolo11n-seg.pt or yolo26n-seg.pt)
model = YOLO("yolo11n-seg.pt")

# Train on your 30–40 labeled plate images
model.train(
    data="/Users/praveen/PycharmProjects/gramPositive/data/yolo_plate_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8
)
