import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# YOLO modeli yükleniyor
model = YOLO("yolov8n.pt")  # Hafif model, istenirse yolov8m/ yolov8l yapılabilir

# Stereo kameraları açıyoruz
left_cam = cv2.VideoCapture(0)  # Sol kamera
right_cam = cv2.VideoCapture("http://10.10.148.93:8080/video")  # Sağ kamera (IP)

# Kameralar kontrol ediliyor
if not left_cam.isOpened():
    print("Sol kamera açılmıyor!")
    exit()

if not right_cam.isOpened():
    print("Sağ kamera açılmıyor! IP adresini kontrol et.")
    exit()

# Stereo kalibrasyon için temel parametreler
chessboard_size = (9, 6)
square_size = 2.5  # mm veya cm cinsinden (senin fiziksel satranç tahtana göre)

# Kalibrasyon verileri (örnek objeler ve imaj köşeleri)
obj_points, img_points_left, img_points_right = [], [], []
objp = np.zeros((np.prod(chessboard_size), 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

frame_left, frame_right = None, None
lock = threading.Lock()

# Kamera görüntülerini sürekli okuma thread'i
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

        time.sleep(0.02)  # CPU dostu döngü

threading.Thread(target=read_camera, daemon=True).start()

# --------- Stereo Kalibrasyon ---------
print("Satranç tahtasını her iki kameraya da gösterin ve 'C' tuşuna basın.")
while True:
    with lock:
        if frame_left is None or frame_right is None:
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
        print("Kalibrasyon görüntüleri kaydedildi.")
        obj_points.append(objp)
        img_points_left.append(corners_left)
        img_points_right.append(corners_right)
    elif key == ord('q'):
        break

cv2.destroyAllWindows()

# Kameralar kalibre ediliyor
print("Kameralar kalibre ediliyor...")
ret_left, mtx_left, dist_left, _, _ = cv2.calibrateCamera(obj_points, img_points_left, gray_left.shape[::-1], None, None)
ret_right, mtx_right, dist_right, _, _ = cv2.calibrateCamera(obj_points, img_points_right, gray_right.shape[::-1], None, None)

# Stereo kalibrasyon
retval, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    obj_points, img_points_left, img_points_right,
    mtx_left, dist_left,
    mtx_right, dist_right,
    gray_left.shape[::-1],
    criteria=(cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5),
    flags=cv2.CALIB_FIX_INTRINSIC
)

# Stereo rectification
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtx_left, dist_left, mtx_right, dist_right, gray_left.shape[::-1], R, T
)

# Undistort ve rectify haritaları
left_map1, left_map2 = cv2.initUndistortRectifyMap(mtx_left, dist_left, R1, P1, gray_left.shape[::-1], cv2.CV_16SC2)
right_map1, right_map2 = cv2.initUndistortRectifyMap(mtx_right, dist_right, R2, P2, gray_right.shape[::-1], cv2.CV_16SC2)

print("Kalibrasyon tamamlandı. Derinlik hesaplamasına geçiliyor.")

# --------- StereoSGBM ve WLS Filtresi ---------
left_matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16 * 8,
    blockSize=7,
    P1=8 * 3 * 7 ** 2,
    P2=32 * 3 * 7 ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=5,
    speckleWindowSize=50,
    speckleRange=1,
    preFilterCap=63,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)

wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=left_matcher)
wls_filter.setLambda(8000)
wls_filter.setSigmaColor(1.5)

# --------- Ana Döngü ---------
while True:
    with lock:
        if frame_left is None or frame_right is None:
            continue
        img_left = cv2.remap(frame_left, left_map1, left_map2, cv2.INTER_LINEAR)
        img_right = cv2.remap(frame_right, right_map1, right_map2, cv2.INTER_LINEAR)

    gray_left_rect = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right_rect = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    # Disparity hesaplama
    disparity_left = left_matcher.compute(gray_left_rect, gray_right_rect).astype(np.int16)
    disparity_right = right_matcher.compute(gray_right_rect, gray_left_rect).astype(np.int16)

    filtered_disp = wls_filter.filter(disparity_left, gray_left_rect, None, disparity_right)

    # Disparity normalizasyonu ve görselleştirme
    disp_vis = cv2.normalize(filtered_disp, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # YOLO ile nesne tespiti
    results = model(img_left)

    # 3D nokta bulutu
    points_3D = cv2.reprojectImageTo3D(filtered_disp, Q)

    object_positions = []

    for box in results.boxes:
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

            cv2.rectangle(img_left, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_left, f"{box.cls[0]}: {distance:.2f} cm", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # Sonuçları göster
    cv2.imshow("Sol Kamera - Nesne Tespiti", img_left)
    cv2.imshow("Derinlik Haritası", disp_color)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

    # JSON çıktısı oluştur
    with open('object_positions.json', 'w') as f:
        json.dump(object_positions, f, indent=4)

cv2.destroyAllWindows()
left_cam.release()
right_cam.release()

# --------- 3D Görselleştirme (İsteğe Bağlı) ---------
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

for obj in object_positions:
    x, y, z = obj["position"]
    ax.scatter(x, y, z, marker='o')
    ax.text(x, y, z, f"ID:{obj['label']}", size=10, zorder=1)

ax.set_xlabel("X (cm)")
ax.set_ylabel("Y (cm)")
ax.set_zlabel("Z (cm)")
ax.set_title("3D Nesne Konumları")

plt.show()
