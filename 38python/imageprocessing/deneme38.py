import cv2
import numpy as np

resim = cv2.imread("image.jpg",0)  #0 grilik verdi
cv2.imshow("original image",resim)
cv2.imwrite("newimage.jpg",resim)

cv2.waitKey(0)
cv2.destroyAllWindows() 