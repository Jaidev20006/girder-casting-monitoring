"""
Girder Fabrication Monitor — Flask App
Run: python app.py --model "path/to/best.pt"

Actual model class IDs (from model.names):
  0 = "0"                → IGNORED
  1 = completed_girder   → S4 · 100%
  2 = curing             → IGNORED
  3 = mold_setup         → S2 · 50%
  4 = reinforcement_cage → S1 · 25%
  5 = wet_pour           → S3 · 75%
"""

import cv2
import time
import base64
import argparse
import threading
import numpy as np
from datetime import datetime
from collections import defaultdict
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO

# ── Stage config — keyed by ACTUAL model class ID ─────────────────────────────
STAGES = {
    1: {"name": "Completed Girder",   "short": "S4", "color": (0, 210, 100),  "hex": "#00E676", "weight": 100},
    3: {"name": "Mold Setup",         "short": "S2", "color": (50, 200, 255), "hex": "#00CFFF", "weight": 50},
    4: {"name": "Reinforcement Cage", "short": "S1", "color": (255, 100, 50), "hex": "#FF6432", "weight": 25},
    5: {"name": "Wet Pour",           "short": "S3", "color": (120, 80, 255), "hex": "#7B68EE", "weight": 75},
}

VALID_IDS = [1, 3, 4, 5]   # class IDs to track; 0 and 2 are ignored
CONF      = 0.45
IOU       = 0.45

app   = Flask(__name__)
model = None

# ── Shared state ──────────────────────────────────────────────────────────────
state = {
    "counts":       {i: 0 for i in VALID_IDS},
    "total":        0,
    "progress_pct": 0.0,
    "fps":          0.0,
    "source":       "idle",
    "history":      [],
    "detections":   [],
}
cam_running = False
cam_lock    = threading.Lock()


# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(frame_bgr):
    results = model(frame_bgr, conf=CONF, iou=IOU, verbose=False)[0]
    counts  = defaultdict(int)
    dets    = []

    for box in results.boxes:
        cls_id     = int(box.cls[0])
        conf_score = float(box.conf[0])
        if cls_id not in STAGES:
            continue                    # skip class 0 ("0") and class 2 (curing)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        counts[cls_id] += 1
        dets.append({
            "stage_id":   cls_id,
            "stage_name": STAGES[cls_id]["name"],
            "conf":       round(conf_score, 2),
            "bbox":       [x1, y1, x2, y2],
        })
        color = STAGES[cls_id]["color"]
        label = f"{STAGES[cls_id]['short']} {conf_score:.2f}"
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame_bgr, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    total = sum(counts.values())
    pct   = compute_progress(counts)
    frame_bgr = draw_hud(frame_bgr, counts, pct)
    return frame_bgr, counts, total, pct, dets


def compute_progress(counts):
    total = sum(counts.get(s, 0) for s in VALID_IDS)
    if not total:
        return 0.0
    weighted = sum(counts.get(s, 0) * STAGES[s]["weight"] for s in VALID_IDS)
    return round(weighted / total, 1)


def draw_hud(img, counts, pct):
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (280, 130), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.putText(img, f"PROGRESS: {pct}%", (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 165, 0), 2)
    # Display in logical order: S1 S2 S3 S4
    display_order = [4, 3, 5, 1]
    y = 58
    for sid in display_order:
        info = STAGES[sid]
        cnt  = counts.get(sid, 0)
        cv2.putText(img, f"{info['short']} {info['name'][:14]}: {cnt}",
                    (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, info["color"], 1)
        y += 18
    return img


def push_state(counts, total, pct, dets, source, fps=0):
    state["counts"]       = {i: counts.get(i, 0) for i in VALID_IDS}
    state["total"]        = total
    state["progress_pct"] = pct
    state["source"]       = source
    state["fps"]          = round(fps, 1)
    state["detections"]   = dets
    state["history"].append({
        "ts":     datetime.now().strftime("%H:%M:%S"),
        "counts": {i: counts.get(i, 0) for i in VALID_IDS},
        "pct":    pct,
    })
    if len(state["history"]) > 60:
        state["history"].pop(0)


# ── Webcam MJPEG ──────────────────────────────────────────────────────────────
def gen_webcam_mjpeg(cam_index):
    global cam_running
    cam_running = True
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    prev_time = time.time()

    while cam_running:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, counts, total, pct, dets = run_inference(frame.copy())
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        push_state(counts, total, pct, dets, "webcam", fps)
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

    cap.release()
    state["source"] = "idle"


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    cam_idx = int(request.args.get("cam", 0))
    return Response(gen_webcam_mjpeg(cam_idx),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stop_cam", methods=["POST"])
def stop_cam():
    global cam_running
    cam_running = False
    state["source"] = "idle"
    return jsonify({"ok": True})


@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No files"}), 400

    all_counts   = defaultdict(int)
    all_dets     = []
    results_list = []

    for f in files:
        data  = np.frombuffer(f.read(), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        annotated, counts, total, pct, dets = run_inference(frame.copy())
        for sid, cnt in counts.items():
            all_counts[sid] += cnt
        all_dets.extend(dets)

        _, buf  = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode()

        results_list.append({
            "filename": f.filename,
            "counts":   {i: counts.get(i, 0) for i in VALID_IDS},
            "total":    total,
            "pct":      pct,
            "image":    img_b64,
        })

    total_all = sum(all_counts.get(s, 0) for s in VALID_IDS)
    overall   = compute_progress(all_counts)
    push_state(all_counts, total_all, overall, all_dets, "image")

    return jsonify({
        "results": results_list,
        "summary": {
            "counts":   {i: all_counts.get(i, 0) for i in VALID_IDS},
            "total":    total_all,
            "progress": overall,
            "stages":   {STAGES[i]["name"]: all_counts.get(i, 0) for i in VALID_IDS},
        },
    })


@app.route("/api/state")
def api_state():
    return jsonify({
        "counts":        state["counts"],
        "total":         state["total"],
        "progress_pct":  state["progress_pct"],
        "fps":           state["fps"],
        "source":        state["source"],
        "history":       state["history"][-20:],
        "stage_names":   {str(i): STAGES[i]["name"]   for i in VALID_IDS},
        "stage_colors":  {str(i): STAGES[i]["hex"]    for i in VALID_IDS},
        "stage_weights": {str(i): STAGES[i]["weight"] for i in VALID_IDS},
    })


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--port",  default=5001, type=int)
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    # Verify class mapping on startup
    print("\nModel class verification:")
    for cid, name in model.names.items():
        status = "✅ TRACKED" if cid in STAGES else "⏭ ignored"
        print(f"  {cid}: {name}  → {status}")
    print(f"\n✅ Ready — open http://localhost:{args.port}\n")

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)