import cv2
import json

spots = []
current_spot = []

def click(event, x, y, flags, param):
    global current_spot, spots
    if event == cv2.EVENT_LBUTTONDOWN:
        current_spot.append([x, y])
        print(f"Point added: {x}, {y}")
        if len(current_spot) == 4:
            spot_id = f"A{len(spots)+1}"
            spots.append({"id": spot_id, "polygon": current_spot.copy()})
            print(f"Spot {spot_id} saved!")
            current_spot = []

cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cv2.namedWindow("Draw Spots")
cv2.setMouseCallback("Draw Spots", click)

print("Click 4 corners of each spot ONE AT A TIME. Press S to save.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    for spot in spots:
        pts = spot["polygon"]
        for i in range(4):
            cv2.line(frame, tuple(pts[i]), tuple(pts[(i+1)%4]), (0,255,0), 2)
        cv2.putText(frame, spot["id"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Draw Spots", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        with open("spots.json", "w") as f:
            json.dump({"spots": spots}, f, indent=2)
        print(f"Saved {len(spots)} spots!")
        break

cap.release()
cv2.destroyAllWindows()