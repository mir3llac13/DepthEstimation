import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("image.jpg")

image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

edges = cv2.Canny(image = image_rgb, threshold1=100, threshold2 =700)

#create subplots
fig,axs = plt.subplots(1, 2 ,figsize=(7,4))

#plot original image
axs[0].imshow(image_rgb)
axs[0].set_title("Original Image")

#plot blurred image
axs[1].imshow(edges)
axs[1].set_title("Image edges")

plt.tight_layout()
plt.show()