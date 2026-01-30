import tensorflow as tf
import os

PATH = 'C:/Users/CYBORG/PycharmProjects/tensorflow_v2/pano'
# Читаем файл с помощью Python в бинарном режиме
with open(f'{PATH}/train/1.jpg', 'rb') as f:
    image_bytes = f.read()

# Конвертируем в тензор и декодируем
image_tensor = tf.io.decode_image(image_bytes, channels=3)
print(f"Success! Image shape: {image_tensor.shape}")