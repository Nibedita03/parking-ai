from flask import Flask, jsonify
from flask_cors import CORS
import cv2
import json
import numpy as np
from ultralytics import YOLO
import threading

app = Flask(__name__)
CORS(app)

model = YOLO("yolov8n.pt")

with open("spots.json") as f:
    data = json.load(f)
spots = data["spots"]

VEHICLE_LABELS = ["car", "truck", "bus", "cell phone","motorcycle", "cell phone"]
spot_status = {spot["id"]: "empty" for spot in spots}

def is_inside(box, polygon):
    pts = np.array(polygon, dtype=np.int32)
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    for x in [x1, x2, (x1+x2)//2]:
        for y in [y1, y2, (y1+y2)//2]:
            if cv2.pointPolygonTest(pts, (x, y), False) >= 0:
                return True
    return False
def detect():
    cap = cv2.VideoCapture(2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        results = model(frame, verbose=False)
        boxes = results[0].boxes
        occupied_now = set()
        for box in boxes:
            label = model.names[int(box.cls)]
            conf = float(box.conf)
            print(f"Detected: {label} conf: {conf:.2f}")
            if label in VEHICLE_LABELS and conf > 0.01:
                coords = box.xyxy[0].tolist()
                for spot in spots:
                    if is_inside(coords, spot["polygon"]):
                        occupied_now.add(spot["id"])
        for spot in spots:
            sid = spot["id"]
            if sid in occupied_now:
                spot_status[sid] = "full"
            else:
                spot_status[sid] = "empty"

@app.route("/status")
def status():
    return jsonify(spot_status)

t = threading.Thread(target=detect, daemon=True)
t.start()

app.run(port=5000)