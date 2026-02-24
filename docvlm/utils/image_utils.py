from PIL import Image

def resize_image_distortion_free(image: Image.Image, max_size: int) -> Image.Image:
    """
    Resize a PIL image proportionally so that its longest side is `max_size`.

    :param image: PIL.Image.Image object to resize
    :param max_size: Maximum size (pixels) for the longest side
    :return: Resized PIL.Image.Image object
    """
    width, height = image.size

    if width > height:
        scale = max_size / float(width)
    else:
        scale = max_size / float(height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized_image = image.resize((new_width, new_height), Image.LANCZOS)
    return resized_image