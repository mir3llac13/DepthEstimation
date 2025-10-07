from sklearn.datasets import load_sample_images
import tensorflow as tf
images = load_sample_images()["images"]

print(images[0].shape)
