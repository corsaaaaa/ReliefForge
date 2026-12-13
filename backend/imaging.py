import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener


def prepare(folder):
    register_heif_opener()
    try:
        with Image.open(
            folder / "upload", formats=["JPEG", "PNG", "WEBP", "HEIF"]
        ) as raw:
            if raw.width * raw.height > 64_000_000 or min(raw.size) < 16:
                raise ValueError(
                    "Допустимо до 64 Мп, не менее 16 пикселей по каждой оси."
                )
            raw.thumbnail((2048, 2048))
            rgba = ImageOps.exif_transpose(raw).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "Не удалось прочитать фото. Нужен JPG, PNG, WEBP или HEIC до 64 Мп."
        ) from exc
    alpha = np.asarray(rgba.getchannel("A"))
    photo = Image.new("RGB", rgba.size, "white")
    photo.paste(rgba, mask=rgba.getchannel("A"))
    photo.save(folder / "photo.png")
    return photo, alpha
