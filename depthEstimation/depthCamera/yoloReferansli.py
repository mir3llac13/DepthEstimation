import cv2
import numpy as np
import threading
from ultralytics import YOLO

# YOLO modeli
model = YOLO("yolov8n.pt")

# IP Webcam bağlantısı
url = "https://10.10.148.93:8080/video"
cap = cv2.VideoCapture(url)

# Referans nesnesi ölçüleri (cm)
REFERENCE_WIDTH = 5  # cm cinsinden genişlik
REFERENCE_DISTANCE = 15  # cm cinsinden uzaklık

REFERENCE_PIXEL_WIDTH = None  
FOCAL_LENGTH = None
calibration_done = False  


frame = None
lock = threading.Lock()

def read_camera():
    global frame
    while True:
        ret, temp_frame = cap.read()
        if ret:
            with lock:
                frame = temp_frame

threading.Thread(target=read_camera, daemon=True).start()

print("Referans nesnesini göstermek için kamerayı aç ve 'C' tuşuna bas.")

while True:
    with lock:
        if frame is None:
            continue
        img = frame.copy()
    results = model(img)

    if not calibration_done:
        for result in results:
            for box in result.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box[:4])
                width = x2 - x1  
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(img, "Referans icin 'C' bas", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # 'C' tuşuna basıldığında referans nesnesini belirle
                if cv2.waitKey(1) & 0xFF == ord('c'):
                    REFERENCE_PIXEL_WIDTH = width
                    if REFERENCE_PIXEL_WIDTH > 0:
                        FOCAL_LENGTH = (REFERENCE_PIXEL_WIDTH * REFERENCE_DISTANCE) / REFERENCE_WIDTH
                        calibration_done = True
                        print(f"Kalibrasyon tamamlandı! FOCAL_LENGTH = {FOCAL_LENGTH:.2f}")
                        break
        if calibration_done:
            continue  
    
    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4]) 
            width = x2 - x1  

           
            if width > 0 and FOCAL_LENGTH is not None:
                distance = (REFERENCE_WIDTH * FOCAL_LENGTH) / width
                cv2.putText(img, f"{int(distance)} cm", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    
    cv2.imshow("YOLO Nesne Tespiti", img)

    # 'Q' tuşuna basıldığında çıkış yap
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
