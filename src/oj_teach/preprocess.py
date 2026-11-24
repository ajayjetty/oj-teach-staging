"""Image decoding shared by training and serving, so both see the same pixels."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

MAX_IMAGE_PIXELS = 64_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class BadImage(ValueError):
    """The bytes are not an image this tool can read."""


def decode(data: bytes, size: int) -> Image.Image:
    """Decode bytes to an upright RGB square of `size` pixels."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise BadImage("The image has too many pixels.")
            upright = ImageOps.exif_transpose(image)
            return upright.convert("RGB").resize((size, size), Image.BILINEAR)
    except BadImage:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise BadImage("The file could not be read as an image.") from error


def original_size(data: bytes) -> tuple[int, int]:
    """Width and height of the stored image, before any resizing."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.width, image.height
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise BadImage("The file could not be read as an image.") from error


def to_array(image: Image.Image) -> np.ndarray:
    """HWC uint8 array."""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def normalize(batch: np.ndarray) -> np.ndarray:
    """NHWC uint8 to NCHW float32 in the range -1 to 1."""
    return (batch.transpose(0, 3, 1, 2).astype(np.float32) / 255.0 - 0.5) / 0.5


def degrade(image: Image.Image, shrink_to: int = 48, jpeg_quality: int = 35) -> Image.Image:
    """Make an image look low quality: shrink, compress, restore its size."""
    width, height = image.size
    small = image.resize((shrink_to, shrink_to), Image.BILINEAR)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=jpeg_quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").resize((width, height), Image.BILINEAR)
