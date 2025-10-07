import cv2
import numpy as np
import threading
import time
import torch
import json
from ultralytics import YOLO

# GPU kontrolü
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Kullanılan cihaz: {device}")

# YOLOv8 yükleme
model = YOLO('yolov8n.pt')
model.to(device)

# Kamera açma ve çözünürlük ayarlama
left_cam = cv2.VideoCapture(0)
right_cam = cv2.VideoCapture("http://10.10.151.16:8080/video")

# Kamera çözünürlük ve FPS ayarı
for cam in [left_cam, right_cam]:
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, 15)

# Kamera kontrol
if not left_cam.isOpened() or not right_cam.isOpened():
    print("Kameralar açılmadı!")
    exit()

# Stereo parametreler
stereo = cv2.StereoBM_create(numDisparities=16, blockSize=15)

frame_left, frame_right = None, None
lock = threading.Lock()

# Kamera okuma thread'i
def capture_frames():
    global frame_left, frame_right
    while True:
        ret_left, img_left = left_cam.read()
        ret_right, img_right = right_cam.read()
        if ret_left and ret_right:
            with lock:
                frame_left = img_left
                frame_right = img_right
        time.sleep(0.01)

threading.Thread(target=capture_frames, daemon=True).start()

# Ana döngü
object_positions = []

while True:
    with lock:
        if frame_left is None or frame_right is None:
            continue
        left = frame_left.copy()
        right = frame_right.copy()

    # YOLO ile nesne tespiti
    results = model.predict(left, imgsz=320, device=device)
    detections = results[0].boxes.xyxy.cpu().numpy()

    # Derinlik hesaplama
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(gray_left, gray_right)
    disparity = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disparity = np.uint8(disparity)

    points_3D = cv2.reprojectImageTo3D(disparity, np.eye(4))

    # Tespit edilen nesnelerin 3D konumları
    objects_in_frame = []
    for det in detections:
        x1, y1, x2, y2 = map(int, det[:4])
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        if 0 <= center_x < disparity.shape[1] and 0 <= center_y < disparity.shape[0]:
            Z = disparity[center_y, center_x]
            X, Y, _ = points_3D[center_y, center_x]
            distance = np.sqrt(X**2 + Y**2 + Z**2)
            
            obj_data = {
                'label': int(det[-1]),
                'position': [float(X), float(Y), float(Z)],
                'distance_cm': float(distance)
            }
            objects_in_frame.append(obj_data)

            cv2.rectangle(left, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(left, f'Distance: {distance:.2f}cm', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    object_positions = objects_in_frame

    # JSON'a yaz
    with open('object_positions.json', 'w') as f:
        json.dump(object_positions, f, indent=4)

    # Görüntü göster
    cv2.imshow('Sol Kamera', left)
    cv2.imshow('Disparity', disparity)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
