import cv2
import numpy as np
 
resim = cv2.imread("richard.jpg")
cv2.imshow("original",resim)

print(resim)

cv2.waitKey(0)
cv2.destroyAllWindows()
