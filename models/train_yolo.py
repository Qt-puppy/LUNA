import os
import shutil
from ultralytics import YOLO


def train_crater_yolo():
    model = YOLO("yolov8n.pt")  # Lightweight nano backbone for fast inference
    results = model.train(
        data="data/craters/data.yaml",
        epochs=30,
        imgsz=512,
        batch=16,
        device="mps",  # Use "cpu" if MPS hits an unsupported op
        project="runs/crater_yolo",
        name="luna_yolov8n",
    )

    os.makedirs("weights", exist_ok=True)
    best_weights = os.path.join(results.save_dir, "weights", "best.pt")
    shutil.copy(best_weights, "weights/crater_yolov8.pt")
    print("Saved crater detector weights to weights/crater_yolov8.pt")


if __name__ == "__main__":
    train_crater_yolo()