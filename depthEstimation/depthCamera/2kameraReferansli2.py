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
right_cam_stream = IPCameraStream("http://10.10.150.11:8080/video")

# Referans nesne ayarları
REFERENCE_WIDTH = 8  # cm
REFERENCE_DISTANCE = 20  # cm
FOCAL_LENGTH = None
calibration_done = False
selected_box = None

# Mesafe düzeltme katsayıları
CORRECTION_FACTORS = [(60, 1.03), (100, 1.05)]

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
                    FOCAL_LENGTH = (pixel_width * REFERENCE_DISTANCE) / REFERENCE_WIDTH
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
    boxes_right = results_right.boxes.xyxy.cpu().numpy()
    target_boxes = boxes_left.copy()

    for box in boxes_left:
        x1, y1, x2, y2 = map(int, box[:4])
        width = x2 - x1

        if selected_box is not None and np.array_equal(box, selected_box):
            cv2.rectangle(frame_left, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame_left, "Referans kutu", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            continue

        if calibration_done and width > 0:
            distance = (REFERENCE_WIDTH * FOCAL_LENGTH) / width
            for threshold, factor in CORRECTION_FACTORS:
                if distance > threshold:
                    distance *= factor
            display_text = f"{distance/100:.2f} m" if distance > 60 else f"{int(distance)} cm"
            cv2.putText(frame_left, display_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.rectangle(frame_left, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if calibration_done and selected_box is not None:
        x1, y1, x2, y2 = map(int, selected_box[:4])
        center_left_x = (x1 + x2) // 2

        min_diff = float('inf')
        matched_box = None
        for box_r in boxes_right:
            x1r, y1r, x2r, y2r = map(int, box_r[:4])
            center_right_x = (x1r + x2r) // 2
            diff = abs(center_left_x - center_right_x)
            if diff < min_diff:
                min_diff = diff
                matched_box = box_r

        if matched_box is not None:
            disparity = abs(center_left_x - ((int(matched_box[0]) + int(matched_box[2])) // 2))
            stereo_distance = (FOCAL_LENGTH * 7) / disparity if disparity != 0 else float('inf')
            stereo_text = f"{stereo_distance/100:.2f} m" if stereo_distance > 60 else f"{int(stereo_distance)} cm"
            cv2.putText(frame_right, f"Stereo: {stereo_text}",
                        (int(matched_box[0]), int(matched_box[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.rectangle(frame_right, (int(matched_box[0]), int(matched_box[1])),
                          (int(matched_box[2]), int(matched_box[3])), (255, 0, 0), 2)

    if not calibration_done:
        cv2.putText(frame_left, "Referans secmek icin tikla", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Disparity map üretimi (gri görüntü ile)
    gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
    disparity_map = stereo_matcher.compute(gray_left, gray_right)
    disp_visual = cv2.normalize(disparity_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    cv2.imshow("Disparity Map", disp_visual)

    cv2.imshow("Sol Kamera", frame_left)
    cv2.imshow("Sag Kamera", frame_right)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam_stream.stop()
cv2.destroyAllWindows()
