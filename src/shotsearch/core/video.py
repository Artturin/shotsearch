"""Reading video files (PyAV): the one frame a video is indexed and shown by."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from shotsearch.core.config import VIDEO_EXTS

# Where tumbler's ffmpeg thumbnailer, which Thunar uses, has libffmpegthumbnailer seek: so a video is
# indexed and shown by the frame Thunar shows for it (without the film strip drawn over it there).
SEEK_PERCENT = 15
# The demuxers for VIDEO_EXTS, and only those, and only local files. FFmpeg goes by the content, so
# without these a file named .mp4 that is really an HLS playlist or a concat script would make it
# open other files or URLs. A name in the list also matches demuxers named like "mov,mp4,m4a,...".
DEMUXERS = "mov,matroska,avi,asf,flv,mpeg,mpegts,ogg"
OPTIONS = {"protocol_whitelist": "file", "format_whitelist": DEMUXERS}
KEYFRAME_PATIENCE = 300  # frames decoded after the seek while waiting for a keyframe


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def load_frame(path: Path, max_pixels: int):
    """The frame Thunar shows for the video at `path`, as an upright RGB image: the first keyframe at
    or after SEEK_PERCENT of its duration (in whole seconds), as libffmpegthumbnailer picks it. Its
    first frame when that seek finds nothing: a short or broken video, or one of unknown length.
    A video over `max_pixels` is refused before any of it is decoded."""
    found = _frame(path, max_pixels, seek=True)
    if found is None:
        found = _frame(path, max_pixels, seek=False)  # opened again, as libffmpegthumbnailer does
    image, rotation = found
    return _upright(image, rotation)


def _check_pixels(width: int, height: int, max_pixels: int):
    from PIL import Image
    pixels = width * height
    if pixels > max_pixels:
        raise Image.DecompressionBombError(
            f"{width}x{height} is {pixels} pixels, more than the {max_pixels} allowed")


def _frame(path: Path, max_pixels: int, seek: bool):
    """-> (RGB image, rotation), or None if the seek found no keyframe."""
    import av
    with _open(path) as container:
        stream = _video_stream(container)
        ctx = stream.codec_context
        _check_pixels(ctx.width, ctx.height, max_pixels)
        ctx.thread_count = 1  # one frame each, and the indexer decodes several videos at once
        target = _seek_target(container, stream) if seek else None
        if target is None:
            for frame in container.decode(stream):
                _check_pixels(frame.width, frame.height, max_pixels)
                return frame.to_image(), frame.rotation
            raise ValueError("no video frame could be decoded")
        try:
            container.seek(target, stream=stream, backward=False)  # to the next keyframe
            for n, frame in enumerate(container.decode(stream)):
                if frame.key_frame:
                    _check_pixels(frame.width, frame.height, max_pixels)
                    return frame.to_image(), frame.rotation
                if n >= KEYFRAME_PATIENCE:
                    break
        except av.FFmpegError:  # no keyframe after the target, or the seek failed
            pass
        return None


def _open(path: Path):
    import av
    try:
        return av.open(str(path), options=OPTIONS)
    except (av.error.ArgumentError, av.error.InvalidDataError) as e:  # ArgumentError: not one of DEMUXERS
        raise ValueError(f"not a video in a known format: {e}") from e


def _video_stream(container):
    """The first video stream that is not a still picture (cover art), else the first one."""
    from av.stream import Disposition
    streams = list(container.streams.video)
    if not streams:
        raise ValueError("no video stream")
    return next((s for s in streams if not s.disposition & Disposition.attached_pic), streams[0])


def _seek_target(container, stream) -> int | None:
    """libffmpegthumbnailer's seek target in the stream's time base: SEEK_PERCENT of the duration in
    whole seconds, after the container's start time. None (the first frame) for 0 seconds, or for a
    duration or time base that is not known."""
    import av
    if container.duration is None or stream.time_base is None:
        return None
    seconds = container.duration // av.time_base * SEEK_PERCENT // 100
    if seconds <= 0:
        return None
    timestamp = seconds * av.time_base + (container.start_time or 0)
    return round(Fraction(timestamp, av.time_base) / stream.time_base)


def _upright(image, rotation: int):
    """`image` turned by the video's display matrix: `rotation` degrees counterclockwise (phones
    store portrait videos as landscape frames with a rotation)."""
    from PIL import Image
    turn = rotation % 360
    transpose = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                 270: Image.Transpose.ROTATE_270}
    if turn == 0:
        return image
    if turn in transpose:
        return image.transpose(transpose[turn])
    return image.rotate(turn, expand=True)  # counterclockwise too
