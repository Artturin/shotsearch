"""Videos: indexed and shown by one frame, the one Thunar shows for them. A FIFO named like a
video is tested with the image one in test_core.py."""
import pytest
from conftest import SEGMENT, colour_of, make_image, make_video
from PIL import Image

from shotsearch.core import IndexOptions, SearchMode, SearchQuery, load_image, load_thumbnail


def opts(*paths, **kw):
    return IndexOptions(paths=list(paths), jobs=2, **kw)


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("videos")
    return {
        "long": make_video(d / "long.mp4", 30),
        "short": make_video(d / "short.mp4", 6),
        "one_keyframe": make_video(d / "one_keyframe.mp4", 30, keyframe_every=1000),
        "portrait": make_video(d / "portrait.mp4", 2, rotation=-90),
    }


def test_a_video_is_read_at_the_first_keyframe_after_15_percent_as_thunar_shows_it(videos):
    """Thunar's video thumbnails come from tumbler's ffmpeg thumbnailer: libffmpegthumbnailer seeks to
    15% of the duration in whole seconds (30 s: 4 s), forward to the next keyframe (6 s, blue). A
    seek to the exact frame would give green, the colour from 3 s to 6 s."""
    assert SEGMENT == 3
    frame = load_image(videos["long"])
    assert (frame.size, frame.mode, colour_of(frame)) == ((64, 48), "RGB", "blue")
    thumb = load_thumbnail(videos["long"], (32, 32))
    assert (thumb.size, colour_of(thumb)) == ((32, 24), "blue")


def test_a_video_without_a_keyframe_to_seek_to_gives_its_first_frame(videos):
    """6 s: 15% is 0 whole seconds. One keyframe only, at the start: the seek forward to 4 s finds
    none, and libffmpegthumbnailer then takes the first frame."""
    assert colour_of(load_image(videos["short"])) == "red"
    assert colour_of(load_image(videos["one_keyframe"])) == "red"


def test_a_video_is_turned_upright_by_its_display_matrix(videos):
    """Phones store a portrait video as landscape frames and a rotation. -90 is a quarter turn
    clockwise: the white corner moves from top left to top right, as ffmpeg itself turns it."""
    frame = load_image(videos["portrait"])
    assert frame.size == (48, 64)
    corners = {(2, 2): "top left", (45, 2): "top right", (2, 61): "bottom left", (45, 61): "bottom right"}
    assert [name for xy, name in corners.items() if min(frame.getpixel(xy)) > 200] == ["top right"]


def test_a_file_named_like_a_video_in_another_format_is_refused(tmp_path, videos, app):
    """FFmpeg goes by the content, not the name: a concat script named .mp4 would make it read the
    files it names (an HLS playlist, URLs too). Only the demuxers of the video extensions are used,
    and only local files. Pillow's .mpg plugin is not used for images either: it cannot decode."""
    from shotsearch.core.images import supported_formats
    pics = tmp_path / "pics"
    pics.mkdir()
    (pics / "long.mp4").write_bytes(videos["long"].read_bytes())
    (pics / "concat.mp4").write_text("ffconcat version 1.0\nfile 'long.mp4'\n")
    Image.new("RGB", (8, 8), (255, 0, 0)).save(pics / "png.mp4", "PNG")
    for name in ("concat.mp4", "png.mp4"):
        for load in (load_image, lambda p: load_thumbnail(p, (8, 8))):
            with pytest.raises(ValueError, match="not a video in a known format"):
                load(pics / name)
    assert "MPEG" not in supported_formats()
    report = app.index(opts(pics))
    assert (report.analysed, report.errors) == (3, 2)
    assert "not a video in a known format" in app.get_image(pics / "concat.mp4").error


def test_a_video_over_the_pixel_limit_is_refused(videos, monkeypatch):
    from shotsearch.core import images
    monkeypatch.setattr(images, "MAX_IMAGE_PIXELS", 3000)  # 64x48 is 3072
    for load in (load_image, lambda p: load_thumbnail(p, (8, 8))):
        with pytest.raises(Image.DecompressionBombError, match="3072 pixels"):
            load(videos["long"])


def test_a_video_with_zero_header_dimensions_still_enforces_max_pixels(videos, monkeypatch):
    """Some containers report 0x0 in codec_context until a frame is decoded: the limit must still
    be enforced on the decoded frame before converting it to a PIL image."""
    from shotsearch.core import video
    real_open = video._open
    real_stream = video._video_stream

    class ZeroHeaderStream:
        def __init__(self, real):
            self._real = real
            self.time_base = real.time_base
            self.codec_context = type("Ctx", (), {"width": 0, "height": 0, "thread_count": 1})()

    class ZeroHeaderContainer:
        def __init__(self, real):
            self._real = real
            self.duration = real.duration
            self.start_time = real.start_time

        def __enter__(self):
            self._real.__enter__()
            return self

        def __exit__(self, *args):
            return self._real.__exit__(*args)

        def seek(self, target, stream, **kw):
            return self._real.seek(target, stream=stream._real, **kw)

        def decode(self, stream):
            return self._real.decode(stream._real)

    monkeypatch.setattr(video, "_open", lambda p: ZeroHeaderContainer(real_open(p)))
    monkeypatch.setattr(video, "_video_stream", lambda c: ZeroHeaderStream(real_stream(c._real)))
    for key in ("long", "short"):  # both the seek loop and the target-is-None loop
        with pytest.raises(Image.DecompressionBombError, match="3072 pixels"):
            video.load_frame(videos[key], max_pixels=100)


def test_videos_are_indexed_and_found_by_their_frame(tmp_path, videos, app):
    pics = tmp_path / "pics"
    make_image(pics / "red.png", "red")
    clip = pics / "clips" / "clip.mp4"
    clip.parent.mkdir()
    clip.write_bytes(videos["long"].read_bytes())
    report = app.index(opts(pics))
    assert (report.analysed, report.errors) == (2, 0)
    record = app.get_image(clip)
    assert (record.width, record.height, record.error) == (64, 48, None)
    results = app.search(SearchQuery("blue", SearchMode.SEMANTIC))
    assert results[0].path == str(clip)
