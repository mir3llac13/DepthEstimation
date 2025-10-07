import cv2
import numpy as np
from ultralytics import YOLO
import threading

# IP kamera için thread sınıfı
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

# Mesafe hesaplama formülü
def estimate_distance(focal_length, baseline_cm, disparity_px):
    if disparity_px <= 0:
        return float('inf')
    return (focal_length * baseline_cm) / disparity_px

# YOLOv8 modeli yükleniyor
model = YOLO("yolov8n.pt")

# Sistem sabit parametreleri
baseline_cm = 7
real_width_cm = 8
known_distance_cm = 15

# Kamera başlat
left_cam = cv2.VideoCapture(0)
right_cam = IPCameraStream("http://10.10.148.93:8080/video")  # ← Kendi IP'ni yaz

# Global değişkenler
reference_selected = False
selected_box = None
focal_length = None

# Mouse tıklaması
def on_mouse_click(event, x, y, flags, param):
    global selected_box, focal_length, reference_selected
    if event == cv2.EVENT_LBUTTONDOWN:
        boxes = param
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_box = box
                width_px = x2 - x1
                focal_length = (width_px * known_distance_cm) / real_width_cm
                reference_selected = True
                print(f"[✓] Nesne seçildi. Focal length: {focal_length:.2f}")
                break

cv2.namedWindow("Sol Kamera")

while True:
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left or not ret_right:
        continue

    # YOLO ile nesne tespiti
    results_left = model(frame_left)[0]
    results_right = model(frame_right)[0]
    boxes_left = results_left.boxes.xyxy.cpu().numpy()
    boxes_right = results_right.boxes.xyxy.cpu().numpy()

    # Mouse ile kutu seçimi
    cv2.setMouseCallback("Sol Kamera", on_mouse_click, boxes_left)

    # Kutuları çiz
    for box in boxes_left:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(frame_left, (x1, y1), (x2, y2), (255, 0, 0), 2)

    for box in boxes_right:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(frame_right, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Uzaklık hesaplama
    if reference_selected and selected_box is not None and focal_length:
        x1, y1, x2, y2 = selected_box.astype(int)
        center_left = (x1 + x2) // 2

        # Sağ kameradaki en yakın merkezi bul
        min_diff = float('inf')
        matched_box = None
        for box in boxes_right:
            x1r, y1r, x2r, y2r = box.astype(int)
            center_right = (x1r + x2r) // 2
            diff = abs(center_right - center_left)
            if diff < min_diff:
                min_diff = diff
                matched_box = box
                disparity = abs(center_left - center_right)

        if matched_box is not None and disparity > 0:
            distance = estimate_distance(focal_length, baseline_cm, disparity)
            cv2.putText(frame_left, f"{distance:.1f} cm", (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Bilgilendirme
    info = "Tiklayarak nesne sec" if not reference_selected else "Uzaklik hesaplandi"
    cv2.putText(frame_left, info, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Görüntüleri göster
    cv2.imshow("Sol Kamera", frame_left)
    cv2.imshow("Sag Kamera", frame_right)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.stop()
cv2.destroyAllWindows()
