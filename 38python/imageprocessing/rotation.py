import cv2
import matplotlib.pyplot as plt

img = cv2.imread("taraqur.jpg")

image_rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

center = (image_rgb.shape[1] // 2, image_rgb.shape[0] // 2)
angle =45
scale = 1.0

rotation_matrix = cv2.getRotationMatrix2D(center , angle , scale)

rotated_image = cv2.warpAffine(image_rgb, rotation_matrix,
                                (img.shape[1], img.shape[0]))

#create subplots
fig, axs = plt.subplots(1, 2 , figsize=(7,4))

#plot original image
axs[0].imshow(image_rgb)
axs[0].set_title("Original Image")

#plot rotated image
axs[1].imshow(rotated_image)
axs[1].set_title("Image Rotation")

#remove ticks from the subplots
#for ax in axs:
 #   ax.set_xticks([])
  #  ax.set_yticks([])

#display the subplots
plt.tight_layout()
plt.show()
