"""Image validation and preprocessing shared by the web service."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = (128, 128)
MAX_PIXELS = 12_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class InvalidImage(ValueError):
    pass


def prepare_image(raw: bytes) -> np.ndarray:
    if not raw:
        raise InvalidImage("Choose an image to upload.")
    try:
        with Image.open(BytesIO(raw)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise InvalidImage("Upload a JPEG, PNG, or WebP image.")
            if source.width < 32 or source.height < 32:
                raise InvalidImage("Image must be at least 32 by 32 pixels.")
            if source.width * source.height > MAX_PIXELS:
                raise InvalidImage("Image dimensions are too large.")
            source.verify()

        with Image.open(BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = ImageOps.fit(image, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
            return np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        if isinstance(exc, InvalidImage):
            raise
        raise InvalidImage("This file is not a valid image.") from exc
