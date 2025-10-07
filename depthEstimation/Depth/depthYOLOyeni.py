import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

left_cam = cv2.VideoCapture(0)
right_cam = cv2.VideoCapture("http://10.10.151.16:8080/video")

if not left_cam.isOpened():
    print("Sol kamera açılmıyor!")
    exit()

if not right_cam.isOpened():
    print("Sağ kamera açılmıyor! IP'yi kontrol et.")
    exit()

chessboard_size = (9, 6)
square_size = 2.5
obj_points, img_points_left, img_points_right = [], [], []

objp = np.zeros((np.prod(chessboard_size), 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

frame_left, frame_right = None, None
lock = threading.Lock()

def read_camera():
    global frame_left, frame_right
    while True:
        ret_left, temp_left = left_cam.read()
        ret_right, temp_right = right_cam.read()

        if ret_left:
            with lock:
                frame_left = temp_left

        if ret_right:
            with lock:
                frame_right = temp_right

        time.sleep(0.02)

threading.Thread(target=read_camera, daemon=True).start()

print("Satranç tahtasını gösterin ve 'C' tuşuna basın.")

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

    if found_left:
        cv2.drawChessboardCorners(img_left, chessboard_size, corners_left, found_left)
    if found_right:
        cv2.drawChessboardCorners(img_right, chessboard_size, corners_right, found_right)

    cv2.imshow("Sol Kamera - Kalibrasyon", img_left)
    cv2.imshow("Sağ Kamera - Kalibrasyon", img_right)

    key = cv2.waitKey(1)
    if key == ord('c') and found_left and found_right:
        print("Görüntüler kaydedildi.")
        obj_points.append(objp)
        img_points_left.append(corners_left)
        img_points_right.append(corners_right)
    elif key == ord('q'):
        break

    time.sleep(0.01)

cv2.destroyAllWindows()
