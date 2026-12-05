"""Open a file or folder in the user's default application."""
import os
import sys

from PySide6.QtCore import QProcess, QUrl
from PySide6.QtGui import QDesktopServices


def uses_xdg_open() -> bool:
    """Whether to run xdg-open ourselves instead of QDesktopServices.openUrl.

    Qt 6 hands openUrl to the desktop portal whenever one is on the session bus, and the portal's
    OpenURI ignores the default applications in mimeapps.list for local files: it shows an app
    chooser every time, until the same app was picked three times for that file type. xdg-open
    opens the default application, as a file manager does. Inside Flatpak or Snap the portal is the
    only way out of the sandbox, so there Qt's way stands."""
    if sys.platform in ("win32", "darwin"):
        return False
    return not (os.path.exists("/.flatpak-info") or "SNAP" in os.environ)


def open_local(path: str) -> bool:
    """Open `path` (a file or folder) detached; False if nothing could be started."""
    if uses_xdg_open():
        started, _pid = QProcess.startDetached("xdg-open", [path])
        if started:
            return True  # without xdg-open installed, Qt's way below may still work
    return QDesktopServices.openUrl(QUrl.fromLocalFile(path))
