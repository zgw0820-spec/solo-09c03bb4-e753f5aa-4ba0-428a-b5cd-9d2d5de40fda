"""Image geometry and strict validation for the grayscale inspection service.

Only 8-bit single-channel PNGs are accepted.  Decoding is done with Pillow,
then the pixel buffer is re-validated through NumPy so a malformed upload
cannot smuggle odd shapes into the model.  Inspection frames must match the
configured size exactly; retake patches may be any size that fits inside it.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImageRejected(ValueError):
    """Raised when the uploaded bytes are not an acceptable grayscale image."""


def _open_gray_png(payload: bytes) -> Image.Image:
    """Decode and validate an 8-bit grayscale PNG, returning the loaded image."""
    if not payload:
        raise ImageRejected("empty body")
    if len(payload) < 8 or not payload.startswith(PNG_SIGNATURE):
        raise ImageRejected("not a PNG file")

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
    except Exception as exc:  # Pillow raises a variety of errors
        raise ImageRejected(f"corrupt PNG: {exc}") from exc

    try:
        image = Image.open(io.BytesIO(payload))
        if image.format != "PNG":
            raise ImageRejected(f"unsupported format {image.format!r}")
        if image.mode != "L":
            raise ImageRejected(
                f"expected 8-bit grayscale (mode 'L'), got mode {image.mode!r}"
            )
        return image
    except ImageRejected:
        raise
    except Exception as exc:
        raise ImageRejected(f"could not decode PNG: {exc}") from exc


def _to_array(image: Image.Image) -> np.ndarray:
    width, height = image.size
    try:
        image.load()
    except Exception as exc:
        raise ImageRejected(f"could not decode PNG: {exc}") from exc
    pixels = np.frombuffer(image.tobytes(), dtype=np.uint8)
    if pixels.size != height * width:
        raise ImageRejected("decoded buffer has an unexpected length")
    return pixels.reshape(height, width).copy()


def load_grayscale_png(payload: bytes, expected_height: int, expected_width: int) -> np.ndarray:
    image = _open_gray_png(payload)
    # Check dimensions *before* decoding pixels, so an oversized or
    # decompression-bomb PNG is rejected without being expanded.
    width, height = image.size
    if (height, width) != (expected_height, expected_width):
        raise ImageRejected(
            f"expected a {expected_width}x{expected_height} image, "
            f"got {width}x{height}"
        )
    return _to_array(image)


def load_patch_png(payload: bytes, max_width: int, max_height: int) -> np.ndarray:
    """Decode a retake patch: grayscale PNG of any size that fits the frame."""
    image = _open_gray_png(payload)
    width, height = image.size
    if not (1 <= width <= max_width and 1 <= height <= max_height):
        raise ImageRejected(
            f"patch must be between 1x1 and {max_width}x{max_height}, "
            f"got {width}x{height}"
        )
    return _to_array(image)


def dump_grayscale_png(pixels: np.ndarray) -> bytes:
    """Encode a 2-D uint8 array as a grayscale PNG (lossless round-trip)."""
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()
