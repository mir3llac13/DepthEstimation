import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  
url = "https://10.10.150.69:8080/video"  
cap = cv2.VideoCapture(url)
FOCAL_LENGTH = 200 
KNOWN_WIDTH = 8.5  

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)

    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])  
            width = x2 - x1  

            if width > 0:
                distance = (KNOWN_WIDTH * FOCAL_LENGTH) / width
                cv2.putText(frame, f"{int(distance)} cm", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("YOLO Nesne Tespiti", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
