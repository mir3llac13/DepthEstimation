import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO

# YOLO modelini yükleme
model = YOLO("yolov8n.pt")

# Kameralar (Sol: Bilgisayar, Sağ: Telefon IP Kamera)
left_cam = cv2.VideoCapture(0)
right_cam = cv2.VideoCapture("http://10.10.151.16:8080/video")

if not left_cam.isOpened():
    print("Sol kamera açılamıyor!")
    exit()

if not right_cam.isOpened():
    print("Sağ kamera açılamıyor! IP adresini ve bağlantıyı kontrol et.")
    exit()


# Stereo Kalibrasyon için değişkenler
chessboard_size = (9, 6)
square_size = 2.5

obj_points = []
img_points_left = []
img_points_right = []

objp = np.zeros((np.prod(chessboard_size), 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

calibration_done = False
frame_left, frame_right = None, None
lock = threading.Lock()

# Kameradan görüntü alma fonksiyonu
def read_camera():
    global frame_left, frame_right
    while True:
        ret_left, temp_left = left_cam.read()
        ret_right, temp_right = right_cam.read()

        if not ret_left:
            print("Sol kameradan görüntü alınamıyor.")
        if not ret_right:
            print("Sağ kameradan görüntü alınamıyor.")


        if ret_left and ret_right:
            with lock:
                frame_left = temp_left
                frame_right = temp_right

        else:
            time.sleep(0.1)        

threading.Thread(target=read_camera, daemon=True).start()

print("Stereo Kalibrasyonu için satranç tahtasını kameraya gösterin ve 'C' tuşuna basın.")

while True:
    with lock:
        if frame_left is None or frame_right is None:
            time.sleep(0.1)
            continue

        img_left = frame_left.copy()
        img_right = frame_right.copy()

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    found_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size, None)
    found_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size, None)

    if found_left and found_right:
        cv2.drawChessboardCorners(img_left, chessboard_size, corners_left, found_left)
        cv2.drawChessboardCorners(img_right, chessboard_size, corners_right, found_right)

        if cv2.waitKey(1) & 0xFF == ord('c'):
            print("Satranç tahtası görüntüleri kaydedildi.")
            obj_points.append(objp)
            img_points_left.append(corners_left)
            img_points_right.append(corners_right)

    cv2.imshow("Sol Kamera - Kalibrasyon", img_left)
    cv2.imshow("Sağ Kamera - Kalibrasyon", img_right)

    if len(obj_points) >= 10:
        print("Stereo kalibrasyon yapılıyor...")
        
        ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
            obj_points, img_points_left, img_points_right, 
            None, None, None, None, gray_left.shape[::-1],
            flags=cv2.CALIB_FIX_INTRINSIC
        )

        baseline = np.linalg.norm(T)
        print(f"Kameralar arasındaki mesafe: {baseline:.2f} cm")

        print("Kalibrasyon tamamlandı!")
        calibration_done = True
        break

cv2.destroyAllWindows()

R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(mtxL, distL, mtxR, distR, gray_left.shape[::-1], R, T)
map1_left, map2_left = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, gray_left.shape[::-1], cv2.CV_16SC2)
map1_right, map2_right = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, gray_right.shape[::-1], cv2.CV_16SC2)

print("Stereo görüntü işleme başlıyor...")

while True:
    with lock:
        if frame_left is None or frame_right is None:
            continue

        img_left = cv2.remap(frame_left, map1_left, map2_left, cv2.INTER_LINEAR)
        img_right = cv2.remap(frame_right, map1_right, map2_right, cv2.INTER_LINEAR)

    results = model(img_left)
    
    stereo = cv2.StereoBM_create(numDisparities=16, blockSize=15)
    grayL = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            depth = Q[2, 3] / (disparity[center_y, center_x] + 1e-6)
            cv2.putText(img_left, f"{int(depth)} cm", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.rectangle(img_left, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Sol Kamera - Nesne Tespiti", img_left)
    cv2.imshow("Sağ Kamera - Stereo", img_right)
    cv2.imshow("Derinlik Haritası", (disparity - disparity.min()) / (disparity.max() - disparity.min()))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()

