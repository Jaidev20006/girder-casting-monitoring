"""
Girder Fabrication Progress Monitor
------------------------------------
- Runs YOLOv8 inference on images/video
- Counts detections per stage
- Computes per-girder stage (highest completed stage wins)
- Outputs progress report (JSON + CSV)
"""

import cv2
import json
import csv
import os
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO

# ── Stage definitions ─────────────────────────────────────────────────────────
STAGES = {
    0: {"name": "Unknown",              "short": "Unknown", "color": (160, 160, 160)},
    1: {"name": "Completed Girder",     "short": "Stage 5", "color": (0, 220, 0)},
    2: {"name": "Curing Girder",        "short": "Stage 4", "color": (50, 255, 150)},
    3: {"name": "Mold Setup",           "short": "Stage 2", "color": (50, 200, 255)},
    4: {"name": "Reinforcement Cage",   "short": "Stage 1", "color": (255, 100, 50)},
    5: {"name": "Wet Concrete",         "short": "Stage 3", "color": (100, 100, 255)},
}

STAGE_WEIGHT = {0: 0, 1: 100, 2: 80, 3: 40, 4: 20, 5: 60}  # % completion per stage

CONF_THRESHOLD = 0.45
IOU_THRESHOLD  = 0.45


# ── Core detector ─────────────────────────────────────────────────────────────
class GirderMonitor:
    def __init__(self, model_path: str):
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.reset()

    def reset(self):
        self.frame_results = []        # per-frame detection dicts
        self.cumulative_counts = defaultdict(int)   # stage_id → total count

    # ── Single image inference ─────────────────────────────────────────────
    def infer_image(self, img_path: str, save_annotated: bool = True) -> dict:
        img = cv2.imread(img_path)
        results = self.model(
            img_path,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )[0]

        stage_counts = defaultdict(int)
        detections = []

        for box in results.boxes:
            cls_id   = int(box.cls[0])
            conf     = float(box.conf[0])
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())

            stage_counts[cls_id] += 1
            self.cumulative_counts[cls_id] += 1

            detections.append({
                "stage_id":   cls_id,
                "stage_name": STAGES[cls_id]["name"],
                "confidence": round(conf, 3),
                "bbox":       [x1, y1, x2, y2],
            })

            # Draw bounding box
            color = STAGES[cls_id]["color"]
            label = f"{STAGES[cls_id]['short']} {conf:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # HUD overlay
        img = self._draw_hud(img, stage_counts)

        if save_annotated:
            out_dir = Path("output/annotated")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / Path(img_path).name
            cv2.imwrite(str(out_path), img)

        frame_data = {
            "image":        img_path,
            "timestamp":    datetime.now().isoformat(),
            "stage_counts": dict(stage_counts),
            "total_detections": sum(stage_counts.values()),
            "detections":   detections,
            "progress_pct": self._compute_progress(stage_counts),
        }
        self.frame_results.append(frame_data)
        return frame_data

    # ── Batch: folder of images ────────────────────────────────────────────
    def infer_folder(self, folder: str) -> list[dict]:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = sorted([
            p for p in Path(folder).iterdir()
            if p.suffix.lower() in exts
        ])
        print(f"Found {len(images)} images in {folder}")
        results = []
        for i, img_path in enumerate(images, 1):
            print(f"  [{i}/{len(images)}] {img_path.name}", end="\r")
            r = self.infer_image(str(img_path))
            results.append(r)
        print()
        return results

    # ── Video inference ────────────────────────────────────────────────────
    def infer_video(self, video_path: str, output_path: str = "output/annotated_video.mp4"):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        frame_no = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_no += 1
            tmp = f"/tmp/girder_frame_{frame_no}.jpg"
            cv2.imwrite(tmp, frame)
            self.infer_image(tmp, save_annotated=False)
            # Write annotated frame
            annotated = self.model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0].plot()
            out.write(annotated)

        cap.release()
        out.release()
        print(f"Annotated video saved → {output_path}")

    # ── Progress computation ───────────────────────────────────────────────
    def _compute_progress(self, stage_counts: dict) -> dict:
        """
        Per-stage progress AND an overall site progress score.
        Overall = weighted sum: count at each stage × its % weight / total girders
        """
        total_girders = sum(stage_counts.values())
        if total_girders == 0:
            return {"overall_pct": 0, "breakdown": {}}

        weighted_sum = sum(
            count * STAGE_WEIGHT[sid]
            for sid, count in stage_counts.items()
        )
        overall_pct = round(weighted_sum / total_girders, 1)

        breakdown = {
            STAGES[sid]["name"]: {
                "count": count,
                "stage_pct": STAGE_WEIGHT[sid],
                "contribution_pct": round(count * STAGE_WEIGHT[sid] / total_girders, 1),
            }
            for sid, count in sorted(stage_counts.items())
        }

        return {"overall_pct": overall_pct, "breakdown": breakdown}

    # ── HUD overlay ───────────────────────────────────────────────────────
    def _draw_hud(self, img, stage_counts: dict):
        overlay = img.copy()
        h, w = img.shape[:2]
        cv2.rectangle(overlay, (10, 10), (340, 180), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
        cv2.putText(img, "GIRDER STAGE MONITOR", (18, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        y = 60
        for sid, info in STAGES.items():
            cnt = stage_counts.get(sid, 0)
            bar_w = min(cnt * 20, 100)
            cv2.rectangle(img, (18, y - 10), (18 + bar_w, y + 2), info["color"], -1)
            cv2.putText(img, f"{info['short']}: {cnt}", (130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, info["color"], 1)
            y += 22
        return img

    # ── Summary report ─────────────────────────────────────────────────────
    def summary(self) -> dict:
        total_images = len(self.frame_results)
        total_detected = sum(r["total_detections"] for r in self.frame_results)

        per_stage = {}
        for sid, info in STAGES.items():
            cnt = self.cumulative_counts.get(sid, 0)
            per_stage[info["name"]] = {
                "stage_id":      sid + 1,
                "total_count":   cnt,
                "avg_per_image": round(cnt / max(total_images, 1), 2),
                "completion_pct": STAGE_WEIGHT[sid],
            }

        # Overall project progress
        weighted = sum(
            self.cumulative_counts.get(sid, 0) * STAGE_WEIGHT[sid]
            for sid in STAGES
        )
        total_all = sum(self.cumulative_counts.values()) or 1
        overall_pct = round(weighted / total_all, 1)

        return {
            "generated_at":       datetime.now().isoformat(),
            "total_images":       total_images,
            "total_detections":   total_detected,
            "per_stage":          per_stage,
            "overall_progress_pct": overall_pct,
            "stage_distribution": {
                STAGES[s]["name"]: self.cumulative_counts.get(s, 0)
                for s in range(5)
            },
        }

    def save_report(self, out_dir: str = "output"):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        s = self.summary()

        # JSON
        json_path = f"{out_dir}/girder_progress_report.json"
        with open(json_path, "w") as f:
            json.dump(s, f, indent=2)

        # CSV — per-stage summary
        csv_path = f"{out_dir}/girder_stage_counts.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "stage_id", "stage_name", "total_count",
                "avg_per_image", "completion_pct"
            ])
            writer.writeheader()
            for name, data in s["per_stage"].items():
                writer.writerow({
                    "stage_id":       data["stage_id"],
                    "stage_name":     name,
                    "total_count":    data["total_count"],
                    "avg_per_image":  data["avg_per_image"],
                    "completion_pct": data["completion_pct"],
                })

        # Frame-level CSV
        frame_csv = f"{out_dir}/girder_frame_detections.csv"
        with open(frame_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "timestamp", "stage_1", "stage_2",
                             "stage_3", "stage_4", "stage_5",
                             "total", "overall_pct"])
            for r in self.frame_results:
                sc = r["stage_counts"]
                writer.writerow([
                    r["image"], r["timestamp"],
                    sc.get(0,0), sc.get(1,0), sc.get(2,0),
                    sc.get(3,0), sc.get(4,0),
                    r["total_detections"],
                    r["progress_pct"]["overall_pct"],
                ])

        print(f"\n📊 Reports saved:")
        print(f"   {json_path}")
        print(f"   {csv_path}")
        print(f"   {frame_csv}")
        return json_path, csv_path, frame_csv


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Girder Fabrication Stage Monitor")
    parser.add_argument("--model",  required=True, help="Path to best.pt")
    parser.add_argument("--source", required=True, help="Image file / folder / video path")
    parser.add_argument("--out",    default="output", help="Output directory")
    args = parser.parse_args()

    monitor = GirderMonitor(args.model)

    src = Path(args.source)
    if src.is_dir():
        monitor.infer_folder(str(src))
    elif src.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        monitor.infer_video(str(src))
    else:
        monitor.infer_image(str(src))

    monitor.save_report(args.out)

    # Print summary to terminal
    s = monitor.summary()
    print("\n" + "="*50)
    print(f"  GIRDER PROGRESS REPORT")
    print("="*50)
    print(f"  Images processed : {s['total_images']}")
    print(f"  Total detections : {s['total_detections']}")
    print(f"  Overall progress : {s['overall_progress_pct']}%")
    print("-"*50)
    for name, data in s["per_stage"].items():
        bar = "█" * data["total_count"] + "░" * max(0, 10 - data["total_count"])
        print(f"  {data['stage_id']}. {name:<25} {bar}  {data['total_count']:>4} detections")
    print("="*50)


if __name__ == "__main__":
    main()
