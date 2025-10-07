import cv2
import numpy as np
import threading
from ultralytics import YOLO

# YOLO modeli veya segmentasyon (ileride değiştirilebilir)
model = YOLO("yolov8n.pt")

# IP kamera sınıfı (thread destekli)
class IPCameraStream:
    def __init__(self, url):
        self.stream = cv2.VideoCapture(url)
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()
        thread = threading.Thread(target=self.update)
        thread.daemon = True
        thread.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.stream.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.ret else (False, None)

    def stop(self):
        self.stopped = True
        self.stream.release()

# Sol kamera: bilgisayar kamerası
left_cam = cv2.VideoCapture(0)
# Sağ kamera: IP kamera thread'li
right_cam_stream = IPCameraStream("http://10.10.148.93:8080/video")

# Referans kutu ayarları
REFERENCE_DISTANCE = 20  # cm
FOCAL_LENGTH = None
calibration_done = False
selected_box = None

# Mesafe düzeltme katsayıları
CORRECTION_FACTORS = [(60, 1.03), (100, 1.05)]

# YOLO sınıf ID -> isim + genişlik eşlemesi
class_data = {
    0: ("person", 40),
    1: ("bicycle", 170),
    2: ("car", 60),
    3: ("motorcycle", 70),
    5: ("bus", 300),
    7: ("truck", 250),
    39: ("bottle", 7),
    56: ("chair", 45),
    67: ("mouse", 8),
    73: ("book", 15),
    75: ("remote", 14)
}

# Sınıf ID'den genişlik ve isim al
def get_class_info(class_id):
    return class_data.get(class_id, ("unknown", 10))

# Tıklanabilir kutular
target_boxes = []
def on_mouse_click(event, x, y, flags, param):
    global selected_box, FOCAL_LENGTH, calibration_done
    if event == cv2.EVENT_LBUTTONDOWN:
        for box in target_boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_box = box
                pixel_width = x2 - x1
                if pixel_width > 0:
                    FOCAL_LENGTH = (pixel_width * REFERENCE_DISTANCE) / 10  # varsayılan 10 cm
                    calibration_done = True
                    print(f"[✓] Referans kutu secildi. FOCAL_LENGTH = {FOCAL_LENGTH:.2f}")
                break

cv2.namedWindow("Sol Kamera")
cv2.setMouseCallback("Sol Kamera", on_mouse_click)

# Disparity için StereoBM
stereo_matcher = cv2.StereoBM_create(numDisparities=64, blockSize=15)

while True:
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam_stream.read()

    if not ret_left or not ret_right:
        continue

    frame_left = cv2.resize(frame_left, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    frame_right = cv2.resize(frame_right, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    results_left = model(frame_left)[0]
    results_right = model(frame_right)[0]

    boxes_left = results_left.boxes.xyxy.cpu().numpy()
    classes_left = results_left.boxes.cls.cpu().numpy()
    boxes_right = results_right.boxes.xyxy.cpu().numpy()
    target_boxes = boxes_left.copy()

    gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
    disparity_map = stereo_matcher.compute(gray_left, gray_right)
    disp_visual = cv2.normalize(disparity_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    color_map = cv2.applyColorMap(disp_visual, cv2.COLORMAP_JET)
    cv2.imshow("Disparity Map", color_map)

    for box, cls in zip(boxes_left, classes_left):
        x1, y1, x2, y2 = map(int, box[:4])
        width = x2 - x1
        class_id = int(cls)
        class_name, real_width = get_class_info(class_id)

        if selected_box is not None and np.array_equal(box, selected_box):
            cv2.rectangle(frame_left, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame_left, f"Referans: {class_name}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            continue

        if calibration_done and width > 0:
            distance = (FOCAL_LENGTH * real_width) / width
            for threshold, factor in CORRECTION_FACTORS:
                if distance > threshold:
                    distance *= factor

            x_center = (x1 + x2) // 2
            y_center = (y1 + y2) // 2
            disp_value = disparity_map[y_center, x_center]
            if disp_value > 0:
                stereo_depth = (FOCAL_LENGTH * 7) / disp_value
            else:
                stereo_depth = float('inf')

            display_text = f"{distance/100:.2f} m" if distance > 60 else f"{int(distance)} cm"
            stereo_text = f"Stereo: {stereo_depth/100:.2f} m" if stereo_depth > 60 else f"Stereo: {int(stereo_depth)} cm"

            cv2.putText(frame_left, f"{class_name}", (x1, y1 - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame_left, display_text, (x1, y1 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame_left, stereo_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        cv2.rectangle(frame_left, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if not calibration_done:
        cv2.putText(frame_left, "Referans secmek icin tikla", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Sol Kamera", frame_left)
    cv2.imshow("Sag Kamera", frame_right)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam_stream.stop()
cv2.destroyAllWindows()
