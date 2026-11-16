"""OCR + semantic search and categorisation for screenshots and memes."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("shotsearch")
except PackageNotFoundError:  # running from a source checkout without installing
    __version__ = "0.0.0+dev"


def main(argv=None):
    from shotsearch.cli import main as _main
    return _main(argv)
