"""Reading image files (Pillow), and the frame of a video (`video`). Frontends use `load_thumbnail`
for previews."""
from __future__ import annotations

import functools
import os
import stat
from pathlib import Path

from shotsearch.core import video
from shotsearch.core.config import IMAGE_EXTS, VIDEO_EXTS

MAX_IMAGE_PIXELS = 400_000_000  # long scrolling screenshots; also the limit for a video's frames


@functools.cache
def supported_extensions() -> frozenset[str]:
    """Extensions the indexer picks up: the images' (`image_extensions`) and the videos'."""
    return image_extensions() | VIDEO_EXTS


@functools.cache
def image_extensions() -> frozenset[str]:
    """Pillow's extensions, HEIC/HEIF, and AVIF when Pillow has it.
    Also registers the HEIF opener with Pillow."""
    import pillow_heif
    pillow_heif.register_heif_opener()
    exts = set(IMAGE_EXTS) | {".heic", ".heif"}
    from PIL import features
    if features.check("avif"):  # built into Pillow 11.3+
        exts.add(".avif")
    return frozenset(exts)


@functools.cache
def supported_formats() -> tuple[str, ...]:
    """The Pillow formats of those extensions: the only ones opened, whatever a file is named.

    Pillow tells a format from the content, so without this PostScript named .png would be handed
    to Ghostscript (which has had ways out of -dSAFER), and any of Pillow's rarely used decoders
    could be reached. A file in one of these formats under another of their names (a JPEG named
    .png) still opens."""
    from PIL import Image
    known = Image.registered_extensions()
    # image_extensions(), not supported_extensions(): Pillow claims .mpg for a plugin that cannot decode
    return tuple(sorted({known[ext] for ext in image_extensions() if ext in known}))


def _flatten(im):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(im)
    if im.has_transparency_data:
        # plain convert("RGB") drops alpha and usually leaves black, hiding dark text from OCR
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return im.convert("RGB")


def _open(path: Path):
    """Image.open of a regular file in one of the `supported_formats`, refusing an image over
    MAX_IMAGE_PIXELS before any of it is decoded. Pillow itself only warns up to twice its limit: a
    95 kB PNG can say it is 28000x28000 and then take gigabytes, times the images loaded in parallel."""
    from PIL import Image
    _require_regular_file(path)
    formats = supported_formats()  # also registers the HEIF opener (reembed doesn't plan first)
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    im = Image.open(path, formats=formats)
    pixels = im.width * im.height
    if pixels > MAX_IMAGE_PIXELS:
        im.close()
        raise Image.DecompressionBombError(
            f"{im.width}x{im.height} is {pixels} pixels, more than the {MAX_IMAGE_PIXELS} allowed")
    return im


def _require_regular_file(path: Path):
    if not stat.S_ISREG(os.stat(path).st_mode):  # a FIFO waits for a writer, /dev/zero never ends
        raise OSError(f"{path}: not a regular file")


def load_image(path: Path):
    """The first frame as an upright RGB image, transparency flattened onto white. For a video
    (told by its name), the frame Thunar shows for it (`video.load_frame`)."""
    if video.is_video(path):
        _require_regular_file(path)
        return video.load_frame(path, MAX_IMAGE_PIXELS)
    with _open(path) as im:
        im.seek(0)  # first frame of GIFs
        return _flatten(im)


def load_thumbnail(path: Path, max_size: tuple[int, int]):
    """Like load_image, scaled down to fit max_size (never up). Much faster for large JPEGs."""
    from PIL import Image
    if video.is_video(path):
        im = load_image(path)
        im.thumbnail(max_size, Image.Resampling.LANCZOS)
        return im
    with _open(path) as im:
        im.seek(0)
        # JPEG can decode straight to 1/2, 1/4 or 1/8 size. Ask for twice the target so the
        # final high-quality resize still has pixels to work with.
        im.draft("RGB", (max_size[0] * 2, max_size[1] * 2))
        im = _flatten(im)
        im.thumbnail(max_size, Image.Resampling.LANCZOS)
        return im
