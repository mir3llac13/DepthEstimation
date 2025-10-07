import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("richard.jpg")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

scale_factor_1 = 3.0

scale_factor_2 = 1/3.0
#   orijinal resim boyutlarını alma işlemi
height,width = image_rgb.shape[:2]
#yeni resim boyutlarını hesaplama işlemi
new_height = int(height * scale_factor_1)
new_width = int(width * scale_factor_1)
#yeniden boyutlandırma işlemi
zoomed_image =  cv2.resize(src =image_rgb,
                           dsize=(new_width,new_height),
                           interpolation=cv2.INTER_CUBIC)
#yeni resmin boyutlarını hesaplama işlemi
new_height1 = int(height * scale_factor_2)
new_width1 = int(width * scale_factor_2)

#boyutlandırılmış resim
scaled_image = cv2.resize(src=image_rgb,
                          dsize=(new_width1,new_height1),
                          interpolation=cv2.INTER_AREA)
#subplot yaratma işlemi
fig,axs = plt.subplots(1,3,figsize=(10,4))

#plot işlemi
axs[0].imshow(image_rgb)
axs[0].set_title("original image shape:" +str(image_rgb.shape))

#plot the zoomed image
axs[1].imshow(zoomed_image)
axs[1].set_title("Zoomed Image Shape: " + str(zoomed_image.shape))

axs[2].imshow(scaled_image)
axs[2].set_title("Scaled Image Shape: "+str(scaled_image.shape))

#remove ticks from subplots
#for ax in axs:
 #   ax.set_xticks([])
  #  ax.set_yticks([])

 #display the subplots
plt.tight_layout()
plt.show()
