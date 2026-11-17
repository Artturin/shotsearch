"""Image decoding for the GUI. These functions run on worker threads and produce
QImage; only the GUI thread turns a QImage into a QPixmap."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QImage

from shotsearch.core import load_thumbnail


def pil_to_qimage(im) -> QImage:
    im = im.convert("RGB")
    data = im.tobytes("raw", "RGB")
    # QImage does not copy the buffer it is given: copy() so the result owns its pixels
    return QImage(data, im.width, im.height, im.width * 3, QImage.Format.Format_RGB888).copy()


def decode_scaled(path: str, max_width: int, max_height: int) -> QImage:
    """The image scaled to fit max_width x max_height device pixels; a null QImage if unreadable."""
    try:
        return pil_to_qimage(load_thumbnail(Path(path), (max(1, max_width), max(1, max_height))))
    except Exception:  # noqa: BLE001 - missing or broken file: the views draw a placeholder
        return QImage()


def decode_thumbnail(path: str, width: int, height: int, dpr: float) -> tuple[str, QImage]:
    """A thumbnail for a `width` x `height` box in logical pixels, rendered at `dpr` so it is
    pixel-for-pixel sharp on scaled (also fractionally scaled) outputs."""
    image = decode_scaled(path, round(width * dpr), round(height * dpr))
    if not image.isNull():
        image.setDevicePixelRatio(dpr)
    return path, image
