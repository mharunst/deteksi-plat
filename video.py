import sys
import cv2
from ultralytics import YOLO

sumber = sys.argv[1] if len(sys.argv) > 1 else 0
model = YOLO("best.pt")
cap = cv2.VideoCapture(sumber)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model.predict(frame, conf=0.4, verbose=False)[0]
    for x1, y1, x2, y2 in r.boxes.xyxy.int().tolist():
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(frame[y1:y2, x1:x2], (51, 51), 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imshow("Deteksi Plat (tekan q)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()