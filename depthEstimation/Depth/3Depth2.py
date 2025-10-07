import cv2
import numpy as np
import threading
import queue
import time
from ultralytics import YOLO
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ----------------------------
# KAMERA PARAMETRELERİ
# ----------------------------
LEFT_CAM_INDEX = 0
RIGHT_CAM_RTSP = "rtsp://10.10.148.93:8080/stream"  # IP kamerada RTSP tercih edildi

# ----------------------------
# SİSTEM AYARLARI
# ----------------------------
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ----------------------------
# KAMERA KURULUMU
# ----------------------------
left_cam = cv2.VideoCapture(LEFT_CAM_INDEX, cv2.CAP_V4L)
right_cam = cv2.VideoCapture(RIGHT_CAM_RTSP, cv2.CAP_FFMPEG)

# Kamera çözünürlüğü ayarlanıyor
left_cam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
left_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# Kamera kontrolü
if not left_cam.isOpened():
    print("Sol kamera açılmadı!")
    exit()
if not right_cam.isOpened():
    print("Sağ IP kamera açılmadı! RTSP linkini kontrol et.")
    exit()

# ----------------------------
# YOLOv8 MODELİ
# ----------------------------
model = YOLO("yolov8n.pt")  # Hafif model, hızlı çalışma için

# ----------------------------
# THREAD VE QUEUE YAPISI
# ----------------------------
frame_queue_left = queue.Queue(maxsize=5)
frame_queue_right = queue.Queue(maxsize=5)

def capture_frames(cam, frame_queue, name=""):
    while True:
        ret, frame = cam.read()
        if not ret:
            print(f"{name} akışı kaybedildi!")
            time.sleep(0.5)
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        time.sleep(0.01)  # CPU tasarrufu için kısa uyku

# Sol ve sağ kamera için thread başlat
threading.Thread(target=capture_frames, args=(left_cam, frame_queue_left, "Sol Kamera"), daemon=True).start()
threading.Thread(target=capture_frames, args=(right_cam, frame_queue_right, "Sağ Kamera"), daemon=True).start()

# ----------------------------
# STEREO PARAMETRELERİ
# ----------------------------
# Stereo kalibrasyon verilerini yükle ya da yukarıdaki gibi hesapla
# Örnek olarak sıfırdan hesaplamak yerine direkt geçiyoruz (daha önce kaydedilmiş olmalı)

# StereoSGBM parametreleri optimize edildi
num_disparities = 16 * 4  # 64 disparities, orta kalite/hız dengesi
block_size = 5

left_matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=num_disparities,
    blockSize=block_size,
    P1=8 * 3 * block_size ** 2,
    P2=32 * 3 * block_size ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
    preFilterCap=63,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=left_matcher)
wls_filter.setLambda(8000)
wls_filter.setSigmaColor(1.5)

# Q matrisi stereoRectify'den geliyor, örnek olarak sabit
Q = np.float32([[1, 0, 0, -FRAME_WIDTH / 2],
                [0, -1, 0, FRAME_HEIGHT / 2],
                [0, 0, 0, -500],
                [0, 0, 1, 0]])

# ----------------------------
# FPS ÖLÇÜM FONKSİYONU
# ----------------------------
def measure_fps(start_time):
    elapsed = time.time() - start_time
    fps = 1 / elapsed if elapsed > 0 else 0
    return fps

# ----------------------------
# ANA DÖNGÜ
# ----------------------------
while True:
    start_time = time.time()

    # Kuyruktan frame alıyoruz
    if frame_queue_left.empty() or frame_queue_right.empty():
        time.sleep(0.01)
        continue

    frame_left = frame_queue_left.get()
    frame_right = frame_queue_right.get()

    # Stereo eşleme için griye çevir
    gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)

    # Disparity hesaplama
    disparity_left = left_matcher.compute(gray_left, gray_right).astype(np.int16)
    disparity_right = right_matcher.compute(gray_right, gray_left).astype(np.int16)

    filtered_disp = wls_filter.filter(disparity_left, gray_left, None, disparity_right)

    # Disparity normalizasyonu
    disp_vis = cv2.normalize(filtered_disp, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # YOLOv8 inference - hız için conf artırıldı
    results = model.predict(frame_left, conf=0.5, iou=0.5, verbose=False)

    # 3D reproject
    points_3D = cv2.reprojectImageTo3D(filtered_disp, Q)

    object_positions = []
    annotated_img = frame_left.copy()

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

        if 0 <= cx < points_3D.shape[1] and 0 <= cy < points_3D.shape[0]:
            point_3d = points_3D[cy, cx]
            distance = np.linalg.norm(point_3d)

            object_positions.append({
                "label": int(box.cls[0]),
                "position": point_3d.tolist(),
                "distance_cm": round(distance, 2)
            })

            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_img, f"{box.cls[0]}: {distance:.2f} cm",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # Sonuç gösterimi
    cv2.imshow("Sol Kamera - Nesne Tespiti", annotated_img)
    cv2.imshow("Derinlik Haritası", disp_color)

    # JSON çıktı
    with open('object_positions.json', 'w') as f:
        json.dump(object_positions, f, indent=4)

    # FPS hesapla ve ekrana yazdır
    fps = measure_fps(start_time)
    print(f"FPS: {fps:.2f}")

    # Çıkış kontrolü
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kaynakları serbest bırak
cv2.destroyAllWindows()
left_cam.release()
right_cam.release()
