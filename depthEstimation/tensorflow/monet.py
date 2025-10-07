import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_addons as tfa
import os
import time
import matplotlib.pyplot as plt


dataset, metadata = tfds.load('cycle_gan/monet2photo', with_info=True, as_supervised=True)
train_monet, train_photo = dataset['trainA'], dataset['trainB']

#görüntü ön işleme
IMG_WIDTH = 256
IMG_HEIGHT = 256
BATCH_SIZE = 1

def preprocess_image(image, label):
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.cast(image, tf.float32)
    image = (image / 127.5) - 1
    return image

train_monet = train_monet.map(preprocess_image).cache().shuffle(1000).batch(BATCH_SIZE)
train_photo = train_photo.map(preprocess_image).cache().shuffle(1000).batch(BATCH_SIZE)


#Downsample / Upsample yardımcı bloklar
def downsample(filters, size, apply_batchnorm=True):
    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Conv2D(filters, size, strides=2, padding='same',
                                      kernel_initializer='he_normal', use_bias=False))
    if apply_batchnorm:
        result.add(tf.keras.layers.BatchNormalization())
    result.add(tf.keras.layers.LeakyReLU())
    return result

def upsample(filters, size, apply_dropout=False):
    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Conv2DTranspose(filters, size, strides=2, padding='same',
                                               kernel_initializer='he_normal', use_bias=False))
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.5))
    result.add(tf.keras.layers.ReLU())
    return result


#generetor U-Net mimarisi benzeri
def Generator():
    inputs = tf.keras.layers.Input(shape=[256, 256, 3])
    down_stack = [
        downsample(64, 4, apply_batchnorm=False),
        downsample(128, 4),
        downsample(256, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
    ]

    up_stack = [
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4),
        upsample(256, 4),
        upsample(128, 4),
        upsample(64, 4),
    ]

    last = tf.keras.layers.Conv2DTranspose(3, 4, strides=2, padding='same', activation='tanh')

    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)
    skips = reversed(skips[:-1])
    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = tf.keras.layers.Concatenate()([x, skip])
    x = last(x)
    return tf.keras.Model(inputs=inputs, outputs=x)


#discriminator(PatchGAN)
def Discriminator():
    inp = tf.keras.layers.Input(shape=[256, 256, 3], name='input_image')
    x = inp

    down1 = downsample(64, 4, False)(x)
    down2 = downsample(128, 4)(down1)
    down3 = downsample(256, 4)(down2)

    zero_pad1 = tf.keras.layers.ZeroPadding2D()(down3)
    conv = tf.keras.layers.Conv2D(512, 4, strides=1, padding='valid')(zero_pad1)
    norm = tf.keras.layers.BatchNormalization()(conv)
    leaky = tf.keras.layers.LeakyReLU()(norm)

    zero_pad2 = tf.keras.layers.ZeroPadding2D()(leaky)
    last = tf.keras.layers.Conv2D(1, 4, strides=1, padding='valid')(zero_pad2)

    return tf.keras.Model(inputs=inp, outputs=last)


#loss fonksiyonları ve eğitim
loss_obj = tf.keras.losses.BinaryCrossentropy(from_logits=True)
LAMBDA = 10

def discriminator_loss(real, generated):
    real_loss = loss_obj(tf.ones_like(real), real)
    generated_loss = loss_obj(tf.zeros_like(generated), generated)
    return (real_loss + generated_loss) * 0.5

def generator_loss(generated):
    return loss_obj(tf.ones_like(generated), generated)

def cycle_loss(real_image, cycled_image):
    return tf.reduce_mean(tf.abs(real_image - cycled_image)) * LAMBDA

def identity_loss(real_image, same_image):
    return tf.reduce_mean(tf.abs(real_image - same_image)) * LAMBDA * 0.5


#model tanımı ve eğitim hazırlığı
generator_g = Generator()  # Photo -> Monet
generator_f = Generator()  # Monet -> Photo

discriminator_x = Discriminator()  # Monet discriminator
discriminator_y = Discriminator()  # Photo discriminator

generator_g_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
generator_f_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
discriminator_x_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
discriminator_y_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)


#sonuç görüntüleme
def generate_images(model, test_input):
    prediction = model(test_input)
    plt.figure(figsize=(12, 6))
    display_list = [test_input[0], prediction[0]]
    title = ['Input Image', 'Translated Image']
    for i in range(2):
        plt.subplot(1, 2, i+1)
        plt.title(title[i])
        plt.imshow((display_list[i] + 1) / 2.0)
        plt.axis('off')
    plt.show()
