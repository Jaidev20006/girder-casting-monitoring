"""
Girder Fabrication Stage Detection - YOLOv8 Training
5 Classes: reinforcement_cage | mold_setup | wet_concrete | curing_girder | completed_girder
"""

from ultralytics import YOLO
import torch

def train():
    # Use yolov8m for better mAP on construction imagery
    model = YOLO("yolov8m.pt")

    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=1216,          # Match ComfyUI generation resolution
        batch=8,
        patience=20,         # Early stopping
        lr0=0.01,
        lrf=0.01,
        mosaic=1.0,
        augment=True,
        degrees=10.0,        # Slight rotation — girders can be angled
        flipud=0.0,          # No vertical flip (gravity matters)
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project="runs/girder",
        name="stage_detection",
        device=0 if torch.cuda.is_available() else "cpu",
        workers=4,
        save=True,
        plots=True,
        val=True,
        verbose=True,
    )

    print(f"\n✅ Training complete. Best model: runs/girder/stage_detection/weights/best.pt")
    return results

if __name__ == "__main__":
    train()
