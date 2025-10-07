import cv2
import numpy as np

# 🔹 Kalibrasyon için kullanılacak bilinen değerler
KNOWN_WIDTH = 6.0  # cm cinsinden su şişesinin genişliği
KNOWN_DISTANCE = 25.0  # cm cinsinden su şişesinin kameraya uzaklığı

# 🔹 Nesne genişliğini ve çerçevesini bulma fonksiyonu
def find_objects(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_objects = []

    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Küçük hataları filtrele
            x, y, w, h = cv2.boundingRect(contour)
            detected_objects.append((x, y, w, h))  # Tespit edilen nesneleri listeye ekle

    return detected_objects

# 🔹 Odak uzunluğunu hesapla
def calculate_focal_length(known_width, known_distance, pixel_width):
    return (pixel_width * known_distance) / known_width

# 🔹 Nesnelerin kameraya uzaklığını hesapla
def distance_to_camera(focal_length, known_width, object_width_in_pixels):
    return (known_width * focal_length) / object_width_in_pixels

# 🎥 Kamera aç
cap = cv2.VideoCapture(0)

# 🔹 Kalibrasyon için kullanıcıdan veri al
print("Su şişesini kameraya göster ve 'c' tuşuna bas.")
while True:
    ret, frame = cap.read()
    cv2.imshow("Calibration", frame)

    key = cv2.waitKey(1)
    if key == ord('c'):  # 'c' tuşuna basınca kalibrasyon yap
        detected_objects = find_objects(frame)
        if detected_objects:
            _, _, object_width_in_pixels, _ = detected_objects[0]  # İlk nesnenin genişliğini al
            focal_length = calculate_focal_length(KNOWN_WIDTH, KNOWN_DISTANCE, object_width_in_pixels)
            print(f"Odak Uzunluğu Hesaplandı: {focal_length}")
            break
        else:
            print("Nesne algılanamadı, tekrar dene.")

cv2.destroyAllWindows()

# 🔹 Gerçek zamanlı mesafe tahmini ve nesne algılama
print("Farklı nesneleri kameraya göster. Çıkış için 'q' tuşuna bas.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    detected_objects = find_objects(frame)

    for (x, y, w, h) in detected_objects:
        distance = distance_to_camera(focal_length, KNOWN_WIDTH, w)

        # 🔹 Çerçeve içine al ve mesafeyi ekrana yaz
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{distance:.2f} cm", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Distance Estimation", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
