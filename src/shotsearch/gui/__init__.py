"""The Qt 6 (PySide6) frontend. Importing this package needs the `gui` extra.

One class per component, each in its own module:

    MainWindow        main_window.py        the window: menus, shortcuts, status bar, settings
    SearchBar         search_bar.py         query field, mode, category filter, limit
    ResultsView       results.py            icon grid (model/view) with ResultsModel + ResultDelegate
    ThumbnailLoader   thumbnails.py         lazy thumbnails behind an LRU cache
    DetailPane        detail_pane.py        preview, OCR text, copy/open buttons
    IndexPanel        index_panel.py        folder, dry run, progress, cancel, summary
    CategoriesDialog  categories_dialog.py  edit categories.json, preview, apply
    SettingsDialog    settings_dialog.py    edit config.json (models, device), preview, apply
    TaskRunner, Task  workers.py            thread pools; core callbacks -> Qt signals
    plain_label, plain_tooltip  plain.py  data shown as text, never as HTML

All work that can take time runs on the TaskRunner's pools and comes back
through signals; widgets are only ever touched from the GUI thread.
"""
from shotsearch.gui.app import run
from shotsearch.gui.main_window import MainWindow

__all__ = ["MainWindow", "run"]
