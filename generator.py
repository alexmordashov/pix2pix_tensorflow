import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import urllib.request
import math

generator = tf.keras.models.load_model('pix2pix_generator.keras', compile=False)


def download_image(url, file_path):
    '''os.makedirs(folder_path, exist_ok=True)
    file_path = os.path.join(folder_path, filename)'''
    try:
        urllib.request.urlretrieve(url, file_path)
        print(f"Изображение сохранено в: {file_path}")
    except Exception as e:
        print(f"Ошибка загрузки: {e}")


def coordinates(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 1 << zoom
    return int((lon + 180.0) / 360.0 * n), int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n), zoom


def preprocess_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [256, 256])  # Размер, использованный в обучении
    image = (image / 127.5) - 1  # Нормализация в диапазон [-1, 1]
    image = tf.expand_dims(image, axis=0)  # Добавление размерности батча: (1, 256, 256, 3)
    return image


def denormalize(image):
    image = (image + 1) * 127.5
    return tf.cast(image, tf.uint8)


latitude, longitude = 57.810772, 40.908709
x, y, z = coordinates(latitude, longitude, 16)
download_image(f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
               'C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/input_satellite.jpg')

'''input_image = preprocess_image('C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/input_satellite.jpg')
output = generator(input_image, training=False)
output_image = denormalize(output[0])
print(output_image.shape)

plt.imshow(output_image.numpy())
plt.axis('off')
plt.show()'''
