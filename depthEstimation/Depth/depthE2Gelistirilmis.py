import cv2
import numpy as np

# 🔹 Kalibrasyon İçin Kullanılacak Değerler
KNOWN_WIDTH = 6.0  # cm cinsinden su şişesinin genişliği
KNOWN_DISTANCE = 30.0  # cm cinsinden su şişesinin kameraya uzaklığı

# 🔹 Nesne Genişliğini Bulmak İçin Kullanılacak Fonksiyon
def find_object_width(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)  # Gürültüyü azaltma için median blur kullanıldı
    edges = cv2.Canny(blurred, 30, 100)  # Kenar tespiti için optimize edilmiş eşik değerleri

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)  # En büyük konturu seç
        area = cv2.contourArea(largest_contour)
        
        if area > 500:  # Küçük ve anlamsız konturları filtrele
            x, y, w, h = cv2.boundingRect(largest_contour)
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Nesneyi çerçeve içine al
            return w  # Piksel cinsinden genişlik
        
    return None

# 🔹 Odak Uzunluğunu Hesapla
def calculate_focal_length(known_width, known_distance, pixel_width):
    return (pixel_width * known_distance) / known_width

# 🔹 Kameradan Gelen Görüntü ile Nesne Mesafesini Bul
def distance_to_camera(focal_length, known_width, object_width_in_pixels):
    return (known_width * focal_length) / object_width_in_pixels

# 🎥 Kamera Aç
cap = cv2.VideoCapture(0)

# 🔹 Kalibrasyon için kullanıcıdan veri al
print("Su şişesini kameraya göster ve 'c' tuşuna bas.")
while True:
    ret, frame = cap.read()
    cv2.imshow("Calibration", frame)

    key = cv2.waitKey(1)
    if key == ord('c'):  # 'c' tuşuna basınca kalibrasyon yap
        object_width_in_pixels = find_object_width(frame)
        if object_width_in_pixels:
            focal_length = calculate_focal_length(KNOWN_WIDTH, KNOWN_DISTANCE, object_width_in_pixels)
            print(f"Odak Uzunluğu Hesaplandı: {focal_length}")
            break
        else:
            print("Nesne algılanamadı, tekrar dene.")

cv2.destroyAllWindows()

# 🔹 Gerçek Zamanlı Mesafe Hesaplama
print("Şimdi farklı nesneleri kameraya göster. Çıkış için 'q' tuşuna bas.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    object_width_in_pixels = find_object_width(frame)
    if object_width_in_pixels:
        distance = distance_to_camera(focal_length, KNOWN_WIDTH, object_width_in_pixels)
        cv2.putText(frame, f"Uzaklik: {distance:.2f} cm", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Distance Estimation", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
