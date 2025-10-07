import cv2
import numpy as np
import threading
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
url = "https://10.10.148.93:8080/video"
cap = cv2.VideoCapture(url)

# Daha büyük referans kutu ve uzaklık
REFERENCE_WIDTH = 8  # cm – artık daha büyük bir kutu
REFERENCE_DISTANCE = 20  # cm – daha güvenli bir mesafe

REFERENCE_PIXEL_WIDTH = None
FOCAL_LENGTH = None
calibration_done = False
selected_box = None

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

# Tıklama ile referans seçimi
def on_mouse_click(event, x, y, flags, param):
    global selected_box, calibration_done, FOCAL_LENGTH
    if event == cv2.EVENT_LBUTTONDOWN:
        for box in param:
            x1, y1, x2, y2 = map(int, box[:4])
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_box = box
                pixel_width = x2 - x1
                if pixel_width > 0:
                    FOCAL_LENGTH = (pixel_width * REFERENCE_DISTANCE) / REFERENCE_WIDTH
                    calibration_done = True
                    print(f"[✓] Referans secildi! FOCAL_LENGTH = {FOCAL_LENGTH:.2f}")
                break

cv2.namedWindow("YOLO Nesne Tespiti")
cv2.setMouseCallback("YOLO Nesne Tespiti", on_mouse_click, None)

while True:
    with lock:
        if frame is None:
            continue
        img = frame.copy()

    # Görüntüyü büyüt (uzak nesneleri daha iyi analiz edebilmek için)
    img = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    results = model(img)
    all_boxes = []

    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])
            all_boxes.append(box)

    cv2.setMouseCallback("YOLO Nesne Tespiti", on_mouse_click, all_boxes)

    for box in all_boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        width = x2 - x1

        if (selected_box is not None and np.array_equal(box, selected_box)):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(img, "Referans kutu", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            continue

        if calibration_done and width > 0:
            distance = (REFERENCE_WIDTH * FOCAL_LENGTH) / width
            cv2.putText(img, f"{int(distance)} cm", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if not calibration_done:
        cv2.putText(img, "Referans secmek icin kutuya tikla", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("YOLO Nesne Tespiti", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
