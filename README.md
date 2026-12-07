# shotsearch screenshots

Images for the [README](https://github.com/Artturin/shotsearch#readme) on `master`, kept on this
branch so that the main history stays free of binary files.

| File | Shows |
|---|---|
| `gui-search.png` | the desktop app, hybrid search for "a cat" |
| `gui-text.png` | the desktop app, a result's text read by OCR |
| `tui-search.png` | the terminal app in kitty, hybrid search for "a cat" |
| `tui-detail.png` | the terminal app's details screen |
| `cli-search.png` | `shotsearch search` in kitty |

They were taken on 2026-12-07 on an index of eight sample pictures, built with
`google/siglip2-so400m-patch14-384` and the default categories, under a home directory of
`/home/user`. The desktop app ran natively on Wayland in a headless sway at scale 1 (Qt's Fusion
style), the terminal app and the command line in kitty in the same sway; `grim` took the
screenshots and `oxipng` compressed them.
