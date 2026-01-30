from PIL import Image

original_image = Image.open(
    "C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/input_satellite.jpg")  # замените на путь к вашему файлу
new_image = Image.new('RGB', (512, 256))
for x in range(256):
    for y in range(256):
        new_image.putpixel((x, y), (128, 128, 128))
new_image.paste(original_image, (256, 0))
new_image.save("C:/Users/CYBORG/PycharmProjects/tensorflow_v2/input_gen_image/image_to_gen.jpg")
