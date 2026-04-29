import cv2
import json
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

with open("spots.json") as f:
    data = json.load(f)
spots = data["spots"]

VEHICLE_LABELS = ["car", "truck", "bus", "motorcycle", "cell phone"]

def is_inside(box, polygon):
    cx = int((box[0] + box[2]) / 2)
    cy = int((box[1] + box[3]) / 2)
    pts = np.array(polygon, dtype=np.int32)
    result = cv2.pointPolygonTest(pts, (cx, cy), False)
    return result >= 0

spot_history = defaultdict(lambda: deque(maxlen=5))

cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    boxes = results[0].boxes
    occupied_now = set()

    for box in boxes:
        label = model.names[int(box.cls)]
        conf = float(box.conf)
        if label in VEHICLE_LABELS and conf > 0.05:
            coords = box.xyxy[0].tolist()
            for spot in spots:
                if is_inside(coords, spot["polygon"]):
                    occupied_now.add(spot["id"])

    for spot in spots:
        sid = spot["id"]
        spot_history[sid].append(1 if sid in occupied_now else 0)
        occupied = sum(spot_history[sid]) > 0

        pts = np.array(spot["polygon"], dtype=np.int32)
        color = (0, 0, 255) if occupied else (0, 255, 0)
        status = "FULL" if occupied else "EMPTY"
        cv2.polylines(frame, [pts], True, color, 2)
        cv2.putText(frame, sid + " " + status, tuple(pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Parking AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()