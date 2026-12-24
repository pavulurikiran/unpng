"""Find the JPEG hidden inside a PNG and store that instead, with every pixel identical."""
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import _unpng as _c

__all__ = ["convert", "decode", "Result"]
_PNG = b"\x89PNG\r\n\x1a\n"


@dataclass
class Result:
    data: bytes
    corrected: int  # pixels an ordinary JPEG decoder shows slightly wrong; decode() fixes them

    @property
    def pure(self):
        """True if an ordinary decoder based on libjpeg-turbo gives exactly the original pixels."""
        return self.corrected == 0


def _plain(png):
    """True for an 8-bit gray or RGB PNG that holds nothing but pixels. Anything else (16 bits, alpha, palette,
    colour profile, gamma, HDR, EXIF, text, resolution, animation, private or trailing data) would be lost.
    bKGD is the one exception: a background hint, without meaning when there is no transparency."""
    if png[:8] != _PNG or len(png) < 33 or png[24] != 8 or png[25] not in (0, 2):
        return False
    at = 8
    while at + 12 <= len(png):
        kind = bytes(png[at + 4 : at + 8])
        if kind not in (b"IHDR", b"IDAT", b"IEND", b"bKGD"):
            return False
        at += 12 + int.from_bytes(png[at : at + 4], "big")
        if kind == b"IEND":
            return at == len(png)
    return False


def _extra(data):
    """What convert() stored in our APP11 segments, or b"" for any other JPEG."""
    out, at = [], 2
    while data[at : at + 1] == b"\xff" and at + 4 <= len(data) and data[at + 1] != 0xDA:
        size = int.from_bytes(data[at + 2 : at + 4], "big")
        if data[at + 1] == 0xEB and data[at + 4 : at + 10] == b"UNPNG\0":
            out.append(data[at + 10 : at + 2 + size])
        at += 2 + size
    return b"".join(out)


def _decode(data):
    im = Image.open(io.BytesIO(data))
    a = np.asarray(im.convert("RGB"))
    extra = _extra(data) if im.format == "JPEG" else b""
    if not extra:
        return a, None
    raw, was_gray = _c.correct(a.tobytes(), extra)
    return np.frombuffer(raw, np.uint8).reshape(a.shape), was_gray


def decode(data) -> np.ndarray:
    """Exact RGB pixels of a file made by convert(), checked against the checksum inside it.

    Raises ValueError if the file was damaged or re-saved. Any other image is decoded as usual.
    """
    return _decode(data)[0]


def convert(image, pure_only=False):
    """Return a Result if `image` hides a JPEG, else None.

    image: PNG bytes (the result is also smaller than those), or an RGB uint8 array.
    The result has been decoded with the installed Pillow and compared with every original pixel.
    pure_only=True accepts only files that need no correction, so existing data loaders stay exact.
    """
    size, gray = None, False
    if isinstance(image, (bytes, bytearray, memoryview)):
        image = bytes(image)
        if not _plain(image):
            return None
        size, gray = len(image), image[25] == 0
        image = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
    a = np.ascontiguousarray(image)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("expected an RGB uint8 array of shape (height, width, 3)")
    found = _c.recover(a.tobytes(), a.shape[1], a.shape[0], gray) if a.size else None
    if found is None:
        return None
    data, wrong = found
    if (size is not None and len(data) >= size) or (pure_only and wrong):
        return None
    try:
        same = np.array_equal(decode(data), a)
    except ValueError:  # this Pillow uses a decoder that behaves differently
        return None
    return Result(data, wrong) if same else None
