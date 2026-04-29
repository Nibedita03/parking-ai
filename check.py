import cv2
import json
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

with open("spots.json") as f:
    data = json.load(f)
spots = data["spots"]

VEHICLE_LABELS = ["car", "truck", "bus", "motorcycle", "cell phone"]

cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    boxes = results[0].boxes

    for box in boxes:
        label = model.names[int(box.cls)]
        conf = float(box.conf)
        if label in VEHICLE_LABELS and conf > 0.01:
            x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].tolist()]
            cv2.rectangle(frame, (x1,y1), (x2,y2), (255,255,0), 2)

    for spot in spots:
        pts = np.array(spot["polygon"], dtype=np.int32)
        cv2.polylines(frame, [pts], True, (0,255,0), 2)
        cv2.putText(frame, spot["id"], tuple(pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Check", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()