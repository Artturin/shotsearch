"""Shared fixtures: a stub embedder and OCR, so no test needs a network or a model download."""
import os
import sys
import threading

# Before anything imports Qt: GUI tests must never open windows on the real display.
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest
from PIL import Image

from shotsearch.core import ModelManager, ShotSearch

# The TUI is not supported on Windows: its tests are not even imported there.
collect_ignore = ["test_tui.py"] if sys.platform == "win32" else []


def posix_only(reason: str):
    """Skip a test of something only POSIX systems have; `reason` says what Windows does instead."""
    return pytest.mark.skipif(sys.platform == "win32", reason=reason)


def symlink_or_skip(link, target):
    """`link.symlink_to(target)`, or skip the test on Windows, where creating a symlink needs
    Developer Mode or an administrator."""
    try:
        link.symlink_to(target)
    except OSError:
        if sys.platform != "win32":
            raise
        pytest.skip("creating symlinks is not allowed here (Windows without Developer Mode)")


COLOURS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}
DIM = 8


class StubEmbedder:
    """Deterministic fake vectors: axis 0/1/2 is how red/green/blue an image is, and a text
    lands on the axis of each colour word it contains. Other text hashes onto the spare axes.

    A model whose name ends in "v2" lays the same information out differently (reversed, and
    two dimensions longer), like a different checkpoint: its vectors only match its own.
    """
    scale = 10.0

    def __init__(self, name="stub/model", device="cpu"):
        self.name, self.device = name, device
        self.text_calls = 0
        self.image_calls = 0
        self.images_embedded = 0

    def _unit(self, v):
        v = np.asarray(v, dtype=np.float32)
        if self.name.endswith("v2"):
            v = np.concatenate([v[::-1], np.zeros(2, dtype=np.float32)])
        n = np.linalg.norm(v)
        return v / n if n else v

    def texts(self, texts):
        self.text_calls += 1
        out = []
        for t in texts:
            v = np.zeros(DIM, dtype=np.float32)
            words = t.lower().split()
            for i, colour in enumerate(COLOURS):
                if colour in words:
                    v[i] = 1.0
            if not v.any():
                v[3 + sum(map(ord, t)) % (DIM - 3)] = 1.0
            out.append(self._unit(v))
        return np.stack(out)

    def images(self, images):
        self.image_calls += 1
        self.images_embedded += len(images)
        out = []
        for im in images:
            r, g, b = (float(c) for c in np.asarray(im.convert("RGB")).reshape(-1, 3).mean(axis=0))
            v = np.zeros(DIM, dtype=np.float32)
            v[:3] = (r, g, b)
            if not v.any():
                v[3] = 1.0
            out.append(self._unit(v))
        return np.stack(out)


class StubOCR:
    """'Reads' the text registered for an image's size, else describes its colour."""

    def __init__(self, params=None, threads=None):
        self.params, self.threads = params, threads
        self.texts: dict[tuple[int, int], str] = {}
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, image):
        with self._lock:
            self.calls += 1
        if image.size in self.texts:
            return self.texts[image.size], 0.9
        r, g, b = image.getpixel((0, 0))
        name = next((n for n, rgb in COLOURS.items() if rgb == (r, g, b)), "plain")
        return f"{name} picture", 0.9


class Stubs:
    """The stub models a test's ModelManager hands out, plus how often each was built."""

    def __init__(self):
        self.embedder_loads = 0
        self.embedder: StubEmbedder | None = None  # the one built last
        self.embedders: dict[str, StubEmbedder] = {}
        self.ocr = StubOCR()

    def make_embedder(self, name, device):
        self.embedder_loads += 1
        self.embedder = self.embedders[name] = StubEmbedder(name, device)
        return self.embedder

    def make_ocr(self, params=None, threads=None):
        self.ocr.params, self.ocr.threads = params, threads
        return self.ocr

    def manager(self) -> ModelManager:
        return ModelManager(device="cpu", embedder_factory=self.make_embedder, ocr_factory=self.make_ocr)


def make_image(path, colour="red", size=(8, 8)):
    """A solid-colour PNG. Different sizes give different file contents (and hashes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, COLOURS.get(colour, colour)).save(path)
    return path


SEGMENT = 3  # seconds of each colour in make_video's videos


def make_video(path, seconds, keyframe_every=SEGMENT, rotation=0, size=(64, 48), fps=10):
    """An MPEG-4 video, red, green and blue in turn for SEGMENT seconds each, with a keyframe every
    `keyframe_every` seconds (none in between) and a white square in its top-left corner.
    `rotation`: degrees counterclockwise in its display matrix, as phones write it."""
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = keyframe_every * fps
        stream.codec_context.options = {"sc_threshold": "1000000000"}  # no extra keyframes at colour changes
        if rotation:
            stream.set_display_rotation(rotation)
        for i in range(seconds * fps):
            im = Image.new("RGB", size, list(COLOURS.values())[i // (SEGMENT * fps) % 3])
            im.paste((255, 255, 255), (0, 0, size[0] // 4, size[1] // 4))
            for packet in stream.encode(av.VideoFrame.from_image(im)):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def colour_of(im, xy=None) -> str:
    """Which of COLOURS a pixel of `im` (default: its centre) is closest to; video coding shifts them a bit."""
    px = im.getpixel(xy or (im.width // 2, im.height // 2))
    return min(COLOURS, key=lambda name: sum(abs(a - b) for a, b in zip(px, COLOURS[name])))


CATEGORIES = {"reddish": "a red picture", "greenish": "a green picture", "bluish": "a blue picture"}


@pytest.fixture(autouse=True)
def no_user_config(monkeypatch, tmp_path):
    """Tests never read (or write) the real ~/.config/shotsearch or ~/.local/share/shotsearch."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.delenv("SHOTSEARCH_PROFILE", raising=False)
    monkeypatch.delenv("SHOTSEARCH_DB", raising=False)
    monkeypatch.delenv("SHOTSEARCH_TUI_IMAGES", raising=False)
    monkeypatch.delenv("TMUX", raising=False)  # the TUI asks tmux about the outer terminal when inside it


@pytest.fixture
def stubs():
    return Stubs()


@pytest.fixture
def app(tmp_path, stubs):
    """A ShotSearch on an empty index in tmp_path, with stub models and its own categories.json."""
    cats = tmp_path / "config" / "categories.json"
    cats.parent.mkdir()
    import json
    cats.write_text(json.dumps(CATEGORIES))
    app = ShotSearch(tmp_path / "db" / "index.db", models=stubs.manager(), categories_path=cats,
                     settings_path=cats.with_name("config.json"))
    yield app
    app.close()


@pytest.fixture
def pics(tmp_path):
    """Three reds of different sizes, one green, one blue."""
    d = tmp_path / "pics"
    make_image(d / "red1.png", "red", (8, 8))
    make_image(d / "red2.png", "red", (9, 9))
    make_image(d / "sub" / "red3.png", "red", (10, 10))
    make_image(d / "green.png", "green", (8, 8))
    make_image(d / "blue.png", "blue", (8, 8))
    return d
