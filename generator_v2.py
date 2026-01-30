import tensorflow as tf
import matplotlib.pyplot as plt
import math
import urllib.request
from PIL import Image


def generate_images(model, test_input, tar):
    prediction = model(test_input, training=True)
    plt.figure(figsize=(15, 15))

    display_list = [test_input[0], prediction[0], tar[0]]
    title = ['Input Image', 'Predicted Image', 'Ground Truth']

    for i in range(3):
        plt.subplot(1, 3, i + 1)
        plt.title(title[i])
        # Getting the pixel values in the [0, 1] range to plot.
        plt.imshow(display_list[i] * 0.5 + 0.5)
        plt.axis('off')
    plt.show()


def load_image_test(image_file):
    input_image, real_image = load(image_file)
    input_image, real_image = resize(input_image, real_image,
                                     256, 256)
    input_image, real_image = normalize(input_image, real_image)
    return input_image, real_image


def normalize(input_image, real_image):
    input_image = (input_image / 127.5) - 1
    real_image = (real_image / 127.5) - 1
    return input_image, real_image


def resize(input_image, real_image, height, width):
    input_image = tf.image.resize(input_image, [height, width],
                                  method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    real_image = tf.image.resize(real_image, [height, width],
                                 method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    return input_image, real_image


def load(image_file):
    image = tf.io.read_file(image_file)
    image = tf.io.decode_jpeg(image)
    w = tf.shape(image)[1]
    w = w // 2
    input_image = image[:, w:, :]
    real_image = image[:, :w, :]
    input_image = tf.cast(input_image, tf.float32)
    real_image = tf.cast(real_image, tf.float32)

    return input_image, real_image


def download_image(url, file_path):
    try:
        urllib.request.urlretrieve(url, file_path)
        print(f"Изображение сохранено в: {file_path}")
    except Exception as e:
        print(f"Ошибка загрузки: {e}")


def coordinates(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 1 << zoom
    return int((lon + 180.0) / 360.0 * n), int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n), zoom


def new_image():
    original_image = Image.open("C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/input_satellite.jpg")
    n_image = Image.new('RGB', (512, 256))
    for x in range(256):
        for y in range(256):
            n_image.putpixel((x, y), (128, 128, 128))
    n_image.paste(original_image, (256, 0))
    n_image.save("C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/input_satellite_1.jpg")


def generate_panorama_image(lat, lon):
    x, y, z = coordinates(lat, lon, 16)
    download_image(f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                   'C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/input_satellite.jpg')
    new_image()
    generator = tf.keras.models.load_model('pix2pix_generator.keras', compile=False)
    test_dataset = tf.data.Dataset.list_files(f'C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/*.jpg')
    test_dataset = test_dataset.map(load_image_test)
    test_dataset = test_dataset.batch(1)

    for example_input, example_target in test_dataset.take(1):
        generate_images(generator, example_input, example_target)


generate_panorama_image(57.839330, 40.905978)
