"""The command-line frontend: argument parsing, output formats, exit codes."""
import json
import os
import sys

import pytest
from conftest import CATEGORIES, colour_of, make_image, make_video, posix_only

from shotsearch import cli


@pytest.fixture
def run(monkeypatch, tmp_path, stubs, capsys):
    """Run `shotsearch --db <tmp> ...` with stub models; returns (exit code, stdout, stderr)."""
    monkeypatch.setattr(cli, "ModelManager", lambda **kw: stubs.manager())
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("NO_COLOR", "1")
    cats = tmp_path / "config" / "shotsearch" / "categories.json"
    cats.parent.mkdir(parents=True)
    cats.write_text(json.dumps(CATEGORIES))
    db = tmp_path / "index.db"

    def run(*argv):
        try:
            code = cli.main(["--db", str(db), *map(str, argv)])
        except SystemExit as e:
            code = e.code
        out = capsys.readouterr()
        return code, out.out, out.err
    return run


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #

def test_db_option_before_or_after_subcommand(monkeypatch, tmp_path):
    monkeypatch.setenv("SHOTSEARCH_DB", str(tmp_path / "env.db"))
    parse = cli.build_parser().parse_args
    assert parse(["stats"]).db == tmp_path / "env.db"
    assert parse(["--db", "/x/before.db", "stats"]).db.name == "before.db"
    assert parse(["stats", "--db", "/x/after.db"]).db.name == "after.db"


@pytest.mark.parametrize("argv", [
    ["index", "--batch-size", "0", "."],
    ["index", "--jobs", "0", "."],
    ["index", "--ocr-params", "{bad", "."],
    ["index", "--ocr-params", "[1]", "."],
    ["search", "-k", "0", "x"],
    ["search", "-t", "-s", "x"],
])
def test_bad_arguments_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(argv)
    assert e.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def test_index_dry_run_then_real(run, pics, tmp_path):
    code, out, _ = run("index", "-n", "-v", pics)
    assert code == 0
    assert out.splitlines()[:8] == [
        "[dry-run] index plan:",
        "       5 to analyse (new or changed)",
        "       0 moved/renamed (analysis reused)",
        "       0 duplicates (analysis copied)",
        "       0 touched (same content, new mtime)",
        "       0 missing from disk (removed from index)",
        "       0 excluded folders skipped",
        "       0 unchanged",
    ]
    assert f"  analyse  {pics / 'blue.png'}" in out
    assert out.splitlines()[-1] == "  would load OCR + google/siglip2-large-patch16-256 and analyse 5 image(s)"
    assert not (tmp_path / "index.db").exists()

    code, out, err = run("index", pics)
    assert code == 0 and out.splitlines()[0] == "index plan:"
    assert "analysing 5/5" in err  # progress goes to stderr
    code, out, _ = run("index", "--keep-missing", pics)
    assert "       0 missing from disk (kept (--keep-missing))" in out and "       5 unchanged" in out


def test_search_output_formats(run, pics):
    run("index", pics)
    code, out, _ = run("search", "-t", "green")
    assert code == 0
    assert out.splitlines() == [f"  1. greenish 1.00    {pics / 'green.png'}", "     [green] picture"]

    code, out, _ = run("search", "-s", "--json", "-k", "1", "green")
    (hit,) = json.loads(out)
    assert list(hit) == ["path", "category", "category_score", "score", "similarity", "snippet"]
    assert hit["path"] == str(pics / "green.png") and hit["snippet"] == "green picture"
    assert hit["similarity"] == pytest.approx(1.0)

    assert run("search", "-t", "--paths", "pict")[0] == 0  # in "picture"
    assert run("search", "-t", "-w", "pict") == (1, "", "no matches\n")  # not a whole word
    assert run("search", "-t", "--whole-words", "--paths", "green")[1] == f"{pics / 'green.png'}\n"

    code, out, _ = run("search", "--paths", "-c", "reddish")
    assert code == 0 and sorted(out.split()) == sorted(str(p) for p in pics.rglob("red*.png"))

    # like grep: 1 for no matches, 2 for an error, so a script can tell them apart
    assert run("search", "-t", "nomatchhere") == (1, "", "no matches\n")
    assert run("search", "--paths", "-t", "nomatchhere") == (1, "", "")
    assert run("search") == (2, "", "shotsearch: error: give a query, a --category, or both\n")
    code, _, err = run("search", "-c", "memes", "x")
    assert code == 2 and err == ("shotsearch: error: no images in category 'memes'; "
                                 "the index has: bluish, greenish, reddish\n")


@posix_only("Windows forbids control characters in file names")
def test_control_characters_in_file_names_are_shown_not_sent_to_the_terminal(run, tmp_path):
    """A downloaded file's name can hold escape sequences: printed as they are, they retitle or clear
    the terminal (OSC 52 even writes the clipboard). Machine output (--paths, --json) stays exact."""
    folder = tmp_path / "evil\x1b[2J"
    name = "x\x1b]0;PWNED\x07.png"
    make_image(folder / name, "green")
    (folder / "broken\x1b[5m.png").write_bytes(b"not an image")
    shown_folder = str(folder).replace("\x1b", "\\x1b")
    outputs = [run("index", "-n", "-v", folder), run("index", folder), run("search", "-t", "green"),
               run("show", folder / name), run("stats", "--errors"), run("prune", "-n", "-v", folder)]
    for _, out, err in outputs:
        assert "\x1b" not in out + err and "\x07" not in out + err
    assert f"{shown_folder}/x\\x1b]0;PWNED\\x07.png" in outputs[2][1]  # visible instead
    assert f"{shown_folder}/broken\\x1b[5m.png" in outputs[4][1]
    assert run("search", "--paths", "-t", "green")[1] == f"{folder / name}\n"


@posix_only("Windows forbids line breaks and control characters in file names")
def test_paths_output_never_splits_a_path_in_two(run, tmp_path, monkeypatch):
    """`search --paths | xargs rm`: a file named "a\\n/home/me/notes.png" read as two paths would
    act on a file that was never found. Left out with a warning; -0 gives every path exactly."""
    folder = tmp_path / "pics"
    two_lines = folder / "a\n.png"
    plain = folder / "b.png"
    make_image(two_lines, "green")
    make_image(plain, "green", (9, 9))
    run("index", folder)

    code, out, err = run("search", "--paths", "-t", "green")
    assert (code, out) == (0, f"{plain}\n")
    assert "a\\x0a.png: left out" in err and "-0" in err
    assert run("search", "-0", "-t", "green")[1:] == (f"{two_lines}\0{plain}\0", "")

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)  # for reading: escaped, none left out
    escaped = str(two_lines).replace("\n", "\\x0a")
    assert run("search", "--paths", "-t", "green")[1:] == (f"{escaped}\n{plain}\n", "")


def test_show_and_stats(run, pics):
    run("index", pics)
    code, out, _ = run("show", pics / "green.png")
    assert code == 0 and out.splitlines() == [
        str(pics / "green.png"), "  category  greenish (1.00)", "  size      8x8, " + str(
            (pics / "green.png").stat().st_size) + " bytes", "  ocr conf  0.90", "", "Text", "green picture"]
    assert run("show", "/nonexistent.png") == (2, "", "shotsearch: error: not in index: /nonexistent.png\n")

    code, out, err = run("stats", "--errors")
    assert code == 0 and err == ""
    assert out.splitlines()[1:5] == ["model      google/siglip2-large-patch16-256",
                                     "images     5 (5 with text, 0 errors)", "categories:",
                                     "  reddish               3   avg score 1.00"]


def test_recategorize_and_stale_warning(run, pics, tmp_path):
    assert run("recategorize")[::2] == (2, "shotsearch: error: index has no embeddings yet; run `index` first\n")
    run("index", pics)
    cats = tmp_path / "config" / "shotsearch" / "categories.json"
    cats.write_text(json.dumps({"warm": "a red picture", "greenish": "a green picture", "bluish": "a blue picture"}))
    assert "categories have changed since images were labelled" in run("stats")[2]
    expected = ["3 of 5 image(s) change category", "         reddish -> warm           3"]
    code, out, _ = run("recategorize", "-n")
    assert code == 0 and out.splitlines() == ["[dry-run] " + expected[0], expected[1]]
    assert "categories have changed" in run("stats")[2]  # the dry run changed nothing
    assert run("recategorize")[1].splitlines() == expected
    assert run("stats")[2] == ""


def test_categories_init(run, tmp_path):
    cats = tmp_path / "config" / "shotsearch" / "categories.json"
    assert run("categories")[1].splitlines()[:2] == [f"categories ({cats}):", "  reddish        a red picture"]
    assert run("categories", "--init") == (2, "", f"shotsearch: error: {cats} already exists\n")
    cats.unlink()
    assert run("categories")[1].splitlines()[0] == "categories (built-in defaults):"
    assert run("categories", "--init", "-n") == (0, f"[dry-run] would write categories to {cats}\n", "")
    assert not cats.exists()
    assert run("categories", "--init") == (0, f"wrote {cats}; edit it, then run `shotsearch recategorize`\n", "")
    assert json.loads(cats.read_text())["meme"] == "a meme with caption text"


def test_prune(run, pics):
    run("index", pics)
    (pics / "green.png").unlink()
    listing = ("[dry-run] 1 index entries point to missing files (would be removed)\n"
               f"  missing  {pics / 'green.png'}\n")
    assert run("prune", "-n") == (0, listing, "")
    assert "images     5 " in run("stats")[1]
    assert run("prune") == (0, "1 index entries point to missing files (removed from index)\n", "")
    assert "images     4 " in run("stats")[1]


def test_errors_exit_with_a_message_not_a_traceback(run, pics, tmp_path):
    assert run("index", tmp_path / "nope") == (
        2, "", f"shotsearch: error: no such file or directory: {tmp_path / 'nope'}\n")
    run("index", pics)
    code, _, err = run("index", "--model", "other/model", pics)
    assert code == 2 and err == (
        "shotsearch: error: index was built with google/siglip2-large-patch16-256; mixing embedding models "
        "breaks search. Use --model google/siglip2-large-patch16-256, switch the index with "
        "`shotsearch reembed --model other/model`, or start a new index with --db.\n")


@pytest.mark.parametrize("argv", [["tui"], ["pick", "x"]])
def test_tui_and_pick_say_at_once_that_windows_is_not_supported(run, monkeypatch, argv):
    monkeypatch.setattr(cli, "on_windows", lambda: True)
    monkeypatch.setattr(cli, "fzf_available", lambda: True)  # refused even with fzf installed
    message = (f"shotsearch: error: `shotsearch {argv[0]}` is not supported on Windows; "
               "use `shotsearch gui` or `shotsearch search`\n")
    assert run(*argv) == (2, "", message)


def test_windows_writes_utf8_where_output_is_redirected(run, tmp_path, monkeypatch):
    """Redirected, Windows' stdout is in the ANSI code page (cp1252 and the like): a file name or
    OCR text outside it, as in `shotsearch search --json x > out.json`, would raise."""
    import io
    pics = tmp_path / "pics"
    make_image(pics / "日本 🙂.png", "red", (8, 8))
    run("index", pics)
    stdout, stderr = io.BytesIO(), io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(stdout, encoding="cp1252"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(stderr, encoding="cp1252"))
    monkeypatch.setattr(cli, "on_windows", lambda: True)
    assert cli.main(["--db", str(tmp_path / "index.db"), "search", "--paths", "-c", "reddish"]) == 0
    sys.stdout.flush()
    assert stdout.getvalue().decode("utf-8") == f"{pics / '日本 🙂.png'}{os.linesep}"
    assert sys.stdout.encoding == "utf-8" and sys.stderr.encoding == "utf-8"
    assert sys.stderr.errors == "backslashreplace"  # a message must never crash on its way out


def test_colours_on_windows_only_where_the_console_takes_them(monkeypatch):
    """The old console window shows escape codes as text unless they are turned on first."""
    from shotsearch.cli import render
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(render, "on_windows", lambda: True)
    monkeypatch.setattr(render, "enable_vt", lambda stream: False)
    assert render.Style(True).b == ""
    monkeypatch.setattr(render, "enable_vt", lambda stream: True)
    assert render.Style(True).b == "\033[1m"
    monkeypatch.setattr(render, "enable_vt", lambda stream: pytest.fail("not a terminal: nothing to turn on"))
    assert render.Style(False).b == ""


def test_a_closed_pipe_on_windows_may_be_einval():
    import errno
    einval = OSError(errno.EINVAL, "Invalid argument")
    assert cli.closed_pipe(BrokenPipeError(), windows=False, stdout_tty=False)
    assert cli.closed_pipe(einval, windows=True, stdout_tty=False)
    assert not cli.closed_pipe(einval, windows=False, stdout_tty=False)
    assert not cli.closed_pipe(einval, windows=True, stdout_tty=True)  # no pipe to have been closed
    # Windows also gives EINVAL for a name it does not allow: that is a real error
    assert not cli.closed_pipe(OSError(errno.EINVAL, "Invalid argument", "C:\\a?b.png"),
                               windows=True, stdout_tty=False)


def test_closed_pipe_closes_devnull_fd(monkeypatch, tmp_path, stubs):
    monkeypatch.setattr(cli, "ModelManager", lambda **kw: stubs.manager())
    monkeypatch.setattr(cli, "cmd_stats", lambda app, args: (_ for _ in ()).throw(BrokenPipeError()))
    opened, duped, closed = [], [], []
    monkeypatch.setattr(cli.os, "open", lambda path, flags: opened.append(path) or 999)
    monkeypatch.setattr(cli.os, "dup2", lambda src, dst: duped.append((src, dst)))
    monkeypatch.setattr(cli.os, "close", closed.append)
    fake_stdout = type("Out", (), {"isatty": lambda self: False, "fileno": lambda self: 1})()
    monkeypatch.setattr(cli.sys, "stdout", fake_stdout)
    assert cli.main(["--db", str(tmp_path / "index.db"), "stats"]) == 141
    assert opened == [os.devnull] and duped == [(999, 1)] and closed == [999]


@posix_only("Windows rejects control characters in path names")
def test_init_and_profiles_escape_control_chars_in_paths(run, tmp_path, monkeypatch):
    bad_cfg = tmp_path / "cfg\x1b[31m"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(bad_cfg))
    for argv in (
        ("categories", "--init", "-n"),
        ("categories", "--init"),
        ("config", "--init", "-n"),
        ("config", "--init"),
        ("profiles", "--create", "work", "-n"),
        ("profiles", "--create", "work"),
        ("profiles",),
    ):
        code, out, err = run(*argv)
        assert code == 0, (argv, err)
        assert "\x1b" not in out and "\\x1b" in out, (argv, out)


@posix_only("`pick` is not supported on Windows")
def test_pick_without_fzf(run, monkeypatch):
    monkeypatch.setattr(cli, "fzf_available", lambda: False)
    assert run("pick", "x") == (2, "", "shotsearch: error: fzf is not installed\n")


@posix_only("`pick` is not supported on Windows")
def test_pick_pipes_results_through_fzf(run, pics, monkeypatch):
    run("index", pics)
    seen = {}

    def fake_fzf(cmd, input, **kw):
        seen["cmd"], seen["input"] = cmd, input
        return type("Proc", (), {"stdout": input.split("\0")[0] + "\0", "returncode": 0})()

    monkeypatch.setattr("shotsearch.cli.picker.shutil.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("shotsearch.cli.picker.subprocess.run", fake_fzf)
    code, out, _ = run("pick", "-c", "greenish")
    assert (code, out) == (0, f"{pics / 'green.png'}\n")
    assert seen["cmd"][0] == "fzf" and "chafa" in seen["cmd"][seen["cmd"].index("--preview") + 1]


@posix_only("`pick` is not supported on Windows")
def test_pick_forces_posix_sh_for_preview(run, pics, monkeypatch):
    import shutil
    run("index", pics)
    seen = {}

    def fake_fzf(cmd, input, **kw):
        seen["env"] = kw.get("env")
        return type("Proc", (), {"stdout": "", "returncode": 130})()

    real_which = shutil.which
    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    monkeypatch.setattr("shotsearch.cli.picker.shutil.which",
                        lambda name: real_which(name) if name == "sh" else f"/bin/{name}")
    monkeypatch.setattr("shotsearch.cli.picker.subprocess.run", fake_fzf)
    run("pick", "-c", "greenish")
    assert seen["env"] is not None
    assert seen["env"]["SHELL"] == (real_which("sh") or "/bin/sh")


@posix_only("`pick` is not supported on Windows")
def test_pick_previews_videos_through_thumbnail(run, tmp_path, monkeypatch):
    """chafa cannot read videos, but reads an image from stdin: when it fails on the file, the
    preview pipes `thumbnail`'s frame into it. Images keep going to chafa directly."""
    import shlex
    import subprocess
    from io import BytesIO

    from PIL import Image
    pics = tmp_path / "pics"
    image = make_image(pics / "red.png")
    video = make_video(pics / "clip one.mp4", 30)
    run("index", pics)
    seen = {}
    real_run = subprocess.run  # the module's own: picker.subprocess.run is replaced below

    def fake_fzf(cmd, input, **kw):
        seen["preview"] = cmd[cmd.index("--preview") + 1]
        return type("Proc", (), {"stdout": "", "returncode": 130})()
    monkeypatch.setattr("shotsearch.cli.picker.shutil.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("shotsearch.cli.picker.subprocess.run", fake_fzf)
    run("pick", "-t", "picture")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stdin_copy = tmp_path / "chafa-stdin"
    (bin_dir / "chafa").write_text(  # reads images named .png, and stdin
        '#!/bin/sh\nfor a; do last=$a; done\n'
        f'if [ "$last" = - ]; then cat > {shlex.quote(str(stdin_copy))}; echo piped; exit 0; fi\n'
        'case $last in *.png) echo "file $last";; *) echo "Unknown file format" >&2; exit 2;; esac\n')
    (bin_dir / "chafa").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
           "FZF_PREVIEW_COLUMNS": "40", "FZF_PREVIEW_LINES": "20"}

    def preview(path):  # as fzf runs it: {} becomes the quoted path
        cmd = seen["preview"].replace("{}", shlex.quote(str(path)))
        return real_run(["sh", "-c", cmd], env=env, capture_output=True, text=True, check=False)
    out = preview(image)
    assert (out.returncode, out.stdout) == (0, f"file {image}\n")
    out = preview(video)
    assert (out.returncode, out.stdout) == (0, "piped\n"), out.stderr
    frame = Image.open(BytesIO(stdin_copy.read_bytes()))
    assert (frame.format, frame.size, colour_of(frame.convert("RGB"))) == ("PNG", (64, 48), "blue")


def test_thumbnail_writes_the_frame_a_video_is_indexed_by(tmp_path, capsysbinary, monkeypatch):
    from io import BytesIO

    from PIL import Image
    video = make_video(tmp_path / "clip.mp4", 30)
    assert cli.main(["thumbnail", str(video)]) == 0
    frame = Image.open(BytesIO(capsysbinary.readouterr().out))
    assert (frame.format, frame.size, colour_of(frame.convert("RGB"))) == ("PNG", (64, 48), "blue")
    (tmp_path / "concat.mp4").write_text("ffconcat version 1.0\nfile 'clip.mp4'\n")
    with pytest.raises(SystemExit) as e:
        cli.main(["thumbnail", str(tmp_path / "concat.mp4")])
    out = capsysbinary.readouterr()
    assert (e.value.code, out.out) == (2, b"")
    assert out.err.decode().startswith(f"shotsearch: error: {tmp_path / 'concat.mp4'}: ValueError: not a video")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with pytest.raises(SystemExit) as e:
        cli.main(["thumbnail", str(video)])
    out = capsysbinary.readouterr()
    assert (e.value.code, out.out) == (2, b"")
    assert b"not writing a PNG to the terminal" in out.err


@posix_only("`pick` is not supported on Windows")
def test_pick_keeps_a_path_with_a_line_break_whole(run, tmp_path, monkeypatch):
    """Paths go to fzf and come back NUL-separated, so a line break in a name cannot make two entries
    of one; what is printed follows `search --paths` and `-0`."""
    folder = tmp_path / "pics"
    two_lines = folder / "a\n.png"
    plain = folder / "b.png"
    make_image(two_lines, "green")
    make_image(plain, "green", (9, 9))
    run("index", folder)
    seen = {}

    def fake_fzf(cmd, input, **kw):  # the user chooses everything
        seen["cmd"], seen["input"] = cmd, input
        return type("Proc", (), {"stdout": input + "\0", "returncode": 0})()

    monkeypatch.setattr("shotsearch.cli.picker.shutil.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("shotsearch.cli.picker.subprocess.run", fake_fzf)
    code, out, err = run("pick", "-t", "green")
    assert "--read0" in seen["cmd"] and "--print0" in seen["cmd"]
    assert sorted(seen["input"].split("\0")) == sorted([str(two_lines), str(plain)])
    assert (code, out) == (0, f"{plain}\n") and "a\\x0a.png: left out" in err
    code, out, err = run("pick", "-0", "-t", "green")
    assert (code, sorted(out.split("\0"))) == (0, sorted(["", str(two_lines), str(plain)])) and err == ""


def test_gui_without_the_extra_explains_what_to_install(run, monkeypatch):
    # as if PySide6 were not installed: forget the GUI package and make every PySide6 import fail
    for name in list(sys.modules):
        if name == "shotsearch.gui" or name.startswith("shotsearch.gui."):
            monkeypatch.delitem(sys.modules, name)
        elif name == "PySide6" or name.startswith("PySide6."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "PySide6", None)
    code, out, err = run("gui")
    assert code == 2 and out == ""
    assert err.startswith("shotsearch: error: the GUI needs PySide6") and "uv sync --extra gui" in err


def test_gui_subcommand_starts_the_gui_with_the_chosen_index(run, monkeypatch, tmp_path):
    gui = pytest.importorskip("shotsearch.gui")
    started = []
    monkeypatch.setattr(gui, "run", lambda **kw: started.append(kw) or 0)
    assert run("gui", "--device", "cpu") == (0, "", "")
    assert started == [{"db_path": tmp_path / "index.db", "device": "cpu", "profile": None}]


@posix_only("the TUI is Linux-only; Windows refuses it")
def test_tui_without_the_extra_explains_what_to_install(run, monkeypatch):
    for name in list(sys.modules):
        if name == "shotsearch.tui" or name.startswith("shotsearch.tui."):
            monkeypatch.delitem(sys.modules, name)
        elif name.split(".")[0] in ("textual", "textual_image"):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "textual", None)
    code, out, err = run("tui")
    assert code == 2 and out == ""
    assert err.startswith("shotsearch: error: the TUI needs Textual") and "uv sync --extra tui" in err


@posix_only("the TUI is Linux-only; Windows refuses it")
def test_tui_subcommand_starts_the_tui_with_the_chosen_index(run, monkeypatch, tmp_path):
    tui = pytest.importorskip("shotsearch.tui")
    started = []
    monkeypatch.setattr(tui, "run", lambda **kw: started.append(kw) or 0)
    assert run("tui", "--device", "cpu", "--images", "kitty") == (0, "", "")
    assert started == [{"db_path": tmp_path / "index.db", "device": "cpu", "profile": None, "images": "kitty"}]
    assert run("tui", "--images", "bogus")[0] == 2  # a usage error


def test_index_and_prune_keep_entries_of_an_empty_folder(run, tmp_path):
    import shutil
    mount = tmp_path / "usb"
    for i in range(3):
        make_image(mount / f"{i}.png", "red", (4 + i, 4))
    run("index", mount)
    shutil.rmtree(mount)
    mount.mkdir()
    code, out, err = run("index", mount)
    assert code == 0 and "       0 missing from disk (removed from index)" in out
    assert f"       3 missing but kept: {mount} is empty (drive not mounted?)" in out
    assert "use --remove-unreachable" in err
    code, out, err = run("prune", "-n")
    assert out.splitlines()[:2] == ["[dry-run] 0 index entries point to missing files (would be removed)",
                                    f"       3 missing but kept: {mount} is empty (drive not mounted?)"]
    assert "images     3 " in run("stats")[1]
    assert run("index", "--remove-unreachable", mount)[0] == 0
    assert "images     0 " in run("stats")[1]


def _cells(text: str) -> int:
    import unicodedata
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
               for c in text)


@pytest.fixture
def tty_progress(capsys, monkeypatch):
    """A pretend 40-column terminal; returns a function giving the progress lines drawn (set
    `Progress.tty`: capsys replaces sys.stderr after fixtures are set up)."""
    from shotsearch.cli import render
    monkeypatch.setattr(render.shutil, "get_terminal_size", lambda fallback: __import__("os").terminal_size((40, 20)))
    return lambda: capsys.readouterr().err.split("\r")[1:]


def test_the_progress_line_fits_the_terminal_with_wide_characters(tty_progress):
    """Wider than the terminal, the line wraps, and each \\r redraws only its last row: a stale row
    piles up on every step. CJK characters take two cells each."""
    from shotsearch.cli.render import Progress
    p = Progress(3, "analysing")
    p.tty = True
    for name in ("/pics/スクリーンショット・東京タワーの写真.png", "/pics/짧은.png", "/pics/plain-name-that-is-long.png"):
        p.step(name)
    lines = tty_progress()
    assert len(lines) == 3
    for line in lines:
        assert _cells(line) == 39, line  # one short of the edge, padded over the previous line
    assert lines[1].startswith("analysing 2/3") and "/pics/짧은" in lines[1]


def test_the_reembed_progress_counts_images_indexed_while_it_ran_once(tty_progress, monkeypatch):
    """A catch-up round reports the grown total with the count so far; that is not another image."""
    from shotsearch.core import ProgressEvent, Stage
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    progress = cli.StageProgress(Stage.REEMBED, "embedding")
    for event in [ProgressEvent(Stage.REEMBED, current=0, total=2),
                  ProgressEvent(Stage.REEMBED, current=1, total=2, path="/p/a.png"),
                  ProgressEvent(Stage.REEMBED, current=2, total=2, path="/p/b.png"),
                  ProgressEvent(Stage.REEMBED, current=2, total=3),  # one more was indexed meanwhile
                  ProgressEvent(Stage.REEMBED, current=3, total=3, path="/p/c.png")]:
        progress(event)
    assert [line.split(" (")[0] for line in tty_progress()] == ["embedding 1/2", "embedding 2/2", "embedding 3/3"]


def test_paths_under_home_are_shortened_to_tilde_except_on_windows():
    """cmd.exe, Explorer and the Run dialog don't expand ~, so on Windows a path is shown in full:
    a ~\\Pictures\\x.png copied from the output would lead nowhere."""
    from pathlib import Path

    from shotsearch.cli.render import tilde
    inside, outside = str(Path.home() / "pics" / "x.png"), str(Path("/elsewhere/x.png").resolve())
    assert tilde(inside, platform="linux") == "~" + inside[len(str(Path.home())):]
    assert tilde(str(Path.home()), platform="linux") == "~"
    assert tilde(outside, platform="linux") == outside
    assert tilde(inside, platform="win32") == inside
