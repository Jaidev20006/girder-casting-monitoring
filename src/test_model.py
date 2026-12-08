from ultralytics import YOLO

model = YOLO(r"C:\Users\Student\Downloads\girder-casting.yolov8\runs\detect\runs\girder\stage_detection-2\weights\best.pt")

print("Model classes:")
for id, name in model.names.items():
    print(f"  {id}: {name}")