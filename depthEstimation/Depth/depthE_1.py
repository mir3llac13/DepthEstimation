import cv2
import numpy as np

# 📌 Bilinen değerler (Referans nesne için)
KNOWN_DISTANCE = 50  # cm cinsinden mesafe
KNOWN_WIDTH = 14  # cm cinsinden nesne genişliği

# 🔍 Fokal uzunluğu hesaplamak için fonksiyon
def find_focal_length(known_distance, known_width, image_width):
    return (image_width * known_distance) / known_width

# 🎯 Nesneyi tespit etmek için gelişmiş fonksiyon
def find_marker(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Gürültü azaltma
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive Threshold ile daha iyi kenar tespiti
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

    # Gürültüyü azaltmak için morfolojik işlemler
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Kenar algılama
    edged = cv2.Canny(thresh, 50, 150)

    # Konturları bul
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None

    # En büyük konturu al ve minimum alan dikdörtgeni hesapla
    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < 500:  # Gürültüyü filtrele
        return None

    marker = cv2.minAreaRect(largest_contour)
    
    return marker

# 📹 Kamerayı başlat
cap = cv2.VideoCapture(0)

# 📷 Referans nesneyi kullanarak fokal uzunluğu hesapla
ret, ref_image = cap.read()
if ret:
    marker = find_marker(ref_image)
    if marker:
        ref_width = marker[1][0]
        focal_length = find_focal_length(KNOWN_DISTANCE, KNOWN_WIDTH, ref_width)
        print(f"🔍 Hesaplanan Fokal Uzunluk: {focal_length:.2f} px")
    else:
        print("⚠️ Referans nesne bulunamadı!")

# 🎥 Kameradan gerçek zamanlı uzaklık tahmini yap
while True:
    ret, frame = cap.read()
    if not ret:
        break

    marker = find_marker(frame)
    if marker:
        perceived_width = marker[1][0]
        distance = (KNOWN_WIDTH * focal_length) / perceived_width

        # 📌 Sonucu ekrana yazdır
        box = cv2.boxPoints(marker)
        box = np.int0(box)
        cv2.drawContours(frame, [box], -1, (0, 255, 0), 2)
        cv2.putText(frame, f"{distance:.2f} cm", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Distance Measurement", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
