"""Profiles: separate indexes with their own, or the default profile's, categories and settings."""
import json
import re
from pathlib import Path

import pytest
from conftest import posix_only
from test_core import opts

from shotsearch import cli
from shotsearch.core import (
    DEFAULT_CATEGORIES,
    DEFAULT_MODEL,
    NoFoldersError,
    ProfileError,
    Settings,
    SettingsError,
    ShotSearch,
    create_profile,
    default_profile,
    list_profiles,
    resolve_profile,
)


def test_locations_follow_xdg_else_the_platform(tmp_path, monkeypatch):
    from shotsearch.core.config import config_dir, data_dir
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "home")
    home = tmp_path / "home"
    xdg = {"XDG_CONFIG_HOME": "/x/config", "XDG_DATA_HOME": "/x/data"}
    windows = {"APPDATA": str(tmp_path / "Roaming"), "LOCALAPPDATA": str(tmp_path / "Local")}
    for platform in ("linux", "win32"):  # the XDG variables win everywhere
        assert config_dir({**xdg, **windows}, platform) == Path("/x/config/shotsearch")
        assert data_dir({**xdg, **windows}, platform) == Path("/x/data/shotsearch")
    assert config_dir(windows, "linux") == home / ".config" / "shotsearch"
    assert data_dir(windows, "linux") == home / ".local" / "share" / "shotsearch"
    # Windows: settings roam with the user, the index (large, of this machine's files) stays local
    assert config_dir(windows, "win32") == tmp_path / "Roaming" / "shotsearch"
    assert data_dir(windows, "win32") == tmp_path / "Local" / "shotsearch"
    assert config_dir({}, "win32") == home / "AppData" / "Roaming" / "shotsearch"
    assert data_dir({"XDG_DATA_HOME": ""}, "win32") == home / "AppData" / "Local" / "shotsearch"


@pytest.fixture
def dirs(tmp_path):
    """(config dir, data dir) of the default profile, as redirected for tests."""
    return tmp_path / "xdg-config" / "shotsearch", tmp_path / "xdg-data" / "shotsearch"


@pytest.fixture
def open_profile(stubs):
    """Open a profile by name with stub models; everything opened is closed afterwards."""
    opened = []

    def open_profile(name=None, **kw):
        app = ShotSearch(models=stubs.manager(), profile=resolve_profile(name), **kw)
        opened.append(app)
        return app
    yield open_profile
    for app in opened:
        app.close()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


# --------------------------------------------------------------------------- #
# where things are
# --------------------------------------------------------------------------- #

def test_default_profile_is_where_everything_was(dirs, open_profile):
    config, data = dirs
    app = open_profile()
    assert app.profile.is_default and app.profile.label == "default"
    assert (app.db_path, app.settings_path, app.categories_path) == (
        data / "index.db", config / "config.json", config / "categories.json")
    assert resolve_profile("default") == resolve_profile(None) == default_profile()
    assert list_profiles() == []


def test_named_profile_has_its_own_directories(dirs, open_profile):
    config, data = dirs
    assert create_profile("work", dry_run=True).config_dir == config / "profiles" / "work"
    assert not (config / "profiles").exists()  # the dry run made nothing
    create_profile("work")
    create_profile("memes-2")
    assert list_profiles() == ["memes-2", "work"]
    app = open_profile("work")
    assert (app.db_path, app.settings_path, app.categories_path) == (
        data / "profiles" / "work" / "index.db", config / "profiles" / "work" / "config.json",
        config / "profiles" / "work" / "categories.json")
    assert not data.exists()  # opening a profile creates nothing either


@pytest.mark.parametrize("name", ["", "a/b", "../x", ".hidden", "with space", "-dash"])
def test_unusable_profile_names(name):
    with pytest.raises(ProfileError):
        create_profile(name)
    with pytest.raises(ProfileError):
        resolve_profile(name)


@pytest.mark.parametrize("name", ["con", "NUL", "Nul.txt", "aux", "prn.x.y", "com1", "LPT9.db", "com0", "work."])
def test_names_windows_cannot_use_are_refused_everywhere(name, dirs):
    """Windows cannot make a folder by these names (devices, or a final dot it would drop). They
    are refused on every system so that profiles can move between them."""
    with pytest.raises(ProfileError, match="cannot be a folder name on Windows"):
        create_profile(name)
    assert not (dirs[0] / "profiles").exists()


def test_names_that_only_start_like_a_windows_device_are_fine():
    assert [create_profile(n).name for n in ("console", "nul-1", "com10", "lpt", "a.b")] == [
        "console", "nul-1", "com10", "lpt", "a.b"]


@posix_only("Windows cannot make such a folder in the first place")
def test_a_profile_made_under_a_windows_device_name_before_still_works(dirs):
    (dirs[0] / "profiles" / "con").mkdir(parents=True)
    assert list_profiles() == ["con"] and resolve_profile("con").name == "con"


def test_unknown_and_duplicate_profiles_are_errors():
    create_profile("work")
    with pytest.raises(ProfileError, match="no profile 'wrok'; there is: default, work"):
        resolve_profile("wrok")  # a typo must not quietly start an empty index
    with pytest.raises(ProfileError, match="already exists"):
        create_profile("work")
    with pytest.raises(ProfileError):
        create_profile("default")


def test_which_index_is_used(dirs, open_profile, tmp_path, monkeypatch):
    config, data = dirs
    create_profile("work")
    write_json(config / "config.json", {"db": str(tmp_path / "from-config.db")})
    assert open_profile().db_path == tmp_path / "from-config.db"
    assert open_profile("work").db_path == data / "profiles" / "work" / "index.db"  # "db" is not inherited

    monkeypatch.setenv("SHOTSEARCH_DB", str(tmp_path / "from-env.db"))
    assert open_profile().db_path == tmp_path / "from-env.db"          # the variable beats config.json...
    assert open_profile("work").db_path == data / "profiles" / "work" / "index.db"  # ...for the default profile only
    assert open_profile(db_path=tmp_path / "explicit.db").db_path == tmp_path / "explicit.db"
    assert open_profile("work", db_path=tmp_path / "explicit.db").db_path == tmp_path / "explicit.db"

    write_json(config / "profiles" / "work" / "config.json", {"db": "indexes/work.db"})
    assert open_profile("work").db_path == config / "profiles" / "work" / "indexes" / "work.db"  # relative to the file
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # what ~ means on Windows
    write_json(config / "profiles" / "work" / "config.json", {"db": "~/w.db"})
    assert open_profile("work").db_path == tmp_path / "home" / "w.db"


def test_broken_profile_config_is_reported_when_opening(dirs, stubs):
    create_profile("work")
    (dirs[0] / "profiles" / "work" / "config.json").write_text("{broken")
    with pytest.raises(SettingsError, match=re.escape(str(Path("work/config.json")))):
        ShotSearch(models=stubs.manager(), profile=resolve_profile("work"))


# --------------------------------------------------------------------------- #
# falling back to the default profile
# --------------------------------------------------------------------------- #

def test_categories_fall_back_per_file(dirs, open_profile):
    config, _ = dirs
    create_profile("work")
    work = open_profile("work")
    assert work.categories() == DEFAULT_CATEGORIES and work.categories_source() is None
    shared = {"a": "prompt a", "b": "prompt b"}
    write_json(config / "categories.json", shared)
    assert work.categories() == shared and work.categories_source() == config / "categories.json"

    diff = work.write_categories({"a": "prompt a", "c": "prompt c"}, dry_run=True)
    assert diff.path == work.categories_path and not diff.existed
    assert (diff.added, diff.removed) == ({"c": "prompt c"}, {"b": "prompt b"})  # against what was in effect
    work.write_categories({"a": "prompt a", "c": "prompt c"})
    assert work.categories() == {"a": "prompt a", "c": "prompt c"}
    assert work.categories_source() == work.categories_path
    assert open_profile().categories() == shared  # the default profile's file is untouched


def test_init_categories_in_a_profile_starts_from_what_it_inherits(dirs, open_profile):
    shared = {"a": "prompt a"}
    write_json(dirs[0] / "categories.json", shared)
    create_profile("work")
    work = open_profile("work")
    work.init_categories()
    assert json.loads(work.categories_path.read_text()) == shared


def test_settings_fall_back_per_key_but_locations_never(dirs, open_profile, tmp_path):
    config, _ = dirs
    write_json(config / "config.json", {"embedding_model": "m1", "device": "cpu", "ocr": {"x": 1},
                                        "db": str(tmp_path / "default.db"), "folders": ["/default/pics"],
                                        "exclude": ["/default/pics/raw"]})
    create_profile("work")
    work = open_profile("work")
    assert work.settings() == Settings("m1", "cpu", {"x": 1})  # all inherited; no db, folders or exclude
    assert work.folders() == [] and work.excluded() == []

    absolute = str(tmp_path / "abs" / "pics")  # a drive letter too on Windows
    write_json(work.settings_path, {"device": "cuda", "folders": ["pics", absolute]})
    assert work.settings() == Settings("m1", "cuda", {"x": 1}, folders=("pics", absolute))
    assert [str(f) for f in work.folders()] == [str(work.settings_path.parent / "pics"), absolute]
    assert open_profile().settings().device == "cpu"

    write_json(config / "config.json", {"embedding_model": "m2", "device": "cpu"})
    assert work.settings().embedding_model == "m2"  # still following the default profile for that key
    assert work.settings().ocr == {}


def test_writing_profile_settings_keeps_only_what_differs(dirs, open_profile):
    config, _ = dirs
    write_json(config / "config.json", {"embedding_model": "m1", "device": "cpu"})
    create_profile("work")
    work = open_profile("work")
    diff = work.write_settings(Settings("m1", "cuda", {"a": 1}, folders=("pics",)), dry_run=True)
    assert diff.changed.keys() == {"device", "ocr", "folders"} and not work.settings_path.exists()
    work.write_settings(Settings("m1", "cuda", {"a": 1}, folders=("pics",)))
    assert json.loads(work.settings_path.read_text()) == {"device": "cuda", "ocr": {"a": 1}, "folders": ["pics"]}
    assert json.loads((config / "config.json").read_text()) == {"embedding_model": "m1", "device": "cpu"}
    write_json(config / "config.json", {"embedding_model": "m9", "device": "cpu"})
    assert work.settings() == Settings("m9", "cuda", {"a": 1}, folders=("pics",))

    create_profile("fresh")
    fresh = open_profile("fresh")
    fresh.init_settings()
    assert json.loads(fresh.settings_path.read_text()) == {"embedding_model": DEFAULT_MODEL}  # differs from "m9"


def test_default_profile_settings_file_can_hold_locations(dirs, open_profile, tmp_path):
    app = open_profile()
    app.write_settings(Settings(db=str(tmp_path / "x.db"), folders=("~/Pictures",)))
    assert json.loads(app.settings_path.read_text()) == {
        "embedding_model": None, "device": "auto", "ocr": {}, "db": str(tmp_path / "x.db"), "folders": ["~/Pictures"]}
    assert open_profile().db_path == tmp_path / "x.db"  # used the next time the profile is opened
    assert app.db_path != tmp_path / "x.db"


@pytest.mark.parametrize("content", ['{"db": ""}', '{"db": 3}', '{"folders": "pics"}', '{"folders": [1]}',
                                     '{"exclude": "raw"}', '{"exclude": [1]}', '{"exclude": [" "]}'])
def test_invalid_locations(dirs, stubs, content):
    (dirs[0]).mkdir(parents=True)
    (dirs[0] / "config.json").write_text(content)
    with pytest.raises(SettingsError):
        ShotSearch(models=stubs.manager())


# --------------------------------------------------------------------------- #
# using profiles
# --------------------------------------------------------------------------- #

def test_profiles_keep_separate_indexes(open_profile, pics):
    create_profile("work")
    work, default = open_profile("work"), open_profile()
    work.index(opts(pics))
    assert work.stats().total == 5 and default.stats().total == 0
    assert work.db_path.exists() and not default.db_path.exists()


def test_index_without_paths_uses_the_profile_folders(open_profile, pics):
    create_profile("work")
    work = open_profile("work")
    with pytest.raises(NoFoldersError) as e:
        work.index(opts(), dry_run=True)
    assert e.value.settings_path == work.settings_path
    work.write_settings(Settings(folders=(str(pics / "sub"), str(pics))))
    report = work.index(opts())
    assert report.analysed == 5 and [str(r) for r in report.plan.roots] == [str(pics / "sub"), str(pics)]
    assert work.index(opts(pics / "sub"), dry_run=True).plan.unchanged == 1  # explicit paths still win


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #

@pytest.fixture
def run(monkeypatch, stubs, capsys):
    monkeypatch.setattr(cli, "ModelManager", lambda **kw: stubs.manager())
    monkeypatch.setenv("NO_COLOR", "1")

    def run(*argv):
        try:
            code = cli.main([str(a) for a in argv])
        except SystemExit as e:
            code = e.code
        out = capsys.readouterr()
        return code, out.out, out.err
    return run


def test_cli_profile_option_before_after_and_from_the_environment(monkeypatch):
    parse = cli.build_parser().parse_args
    assert parse(["stats"]).profile is None and parse(["stats"]).db_given is False
    assert parse(["--profile", "a", "stats"]).profile == "a"
    assert parse(["stats", "--profile", "b"]).profile == "b"
    assert parse(["stats", "--db", "/x.db"]).db_given and parse(["--db", "/x.db", "stats"]).db_given
    monkeypatch.setenv("SHOTSEARCH_PROFILE", "env")
    parse = cli.build_parser().parse_args
    assert parse(["stats"]).profile == "env" and parse(["--profile", "flag", "stats"]).profile == "flag"


def test_cli_profiles_create_and_list(run, dirs, pics):
    config, data = dirs
    assert run("profiles")[1].splitlines() == [
        f"profiles ({config / 'profiles'}):", f"* default             0 images  {data / 'index.db'}"]
    code, out, _ = run("profiles", "--create", "work", "-n")
    assert code == 0 and out.startswith("[dry-run] would create profile work in ") and list_profiles() == []
    assert run("profiles", "--create", "work")[0] == 0 and list_profiles() == ["work"]
    assert run("profiles", "--create", "work")[::2] == (
        2, f"shotsearch: error: profile 'work' already exists ({config / 'profiles' / 'work'})\n")

    write_json(config / "profiles" / "work" / "config.json", {"folders": [str(pics)]})
    assert run("--profile", "work", "index")[0] == 0  # no paths: the profile's folders
    _, out, _ = run("--profile", "work", "profiles")
    assert out.splitlines()[1:] == [
        f"  default             0 images  {data / 'index.db'}",
        f"* work                5 images  {data / 'profiles' / 'work' / 'index.db'}",
        f"    folder  {pics}",
    ]


def test_cli_profile_selects_index_categories_and_settings(run, dirs, pics):
    config, data = dirs
    run("profiles", "--create", "work")
    write_json(config / "categories.json", {"reddish": "a red picture", "other": "a green or blue picture"})
    assert run("index", pics, "--profile", "work")[0] == 0
    _, out, _ = run("stats", "--profile", "work")
    assert out.splitlines()[0] == f"index      {data / 'profiles' / 'work' / 'index.db'}"
    assert "images     5 " in out and "  reddish " in out and "  other " in out  # the default profile's categories
    assert "images     0 " in run("stats")[1]  # the default profile has its own, empty index
    assert run("search", "-t", "--paths", "green", "--profile", "work")[1].strip() == str(pics / "green.png")
    assert run("search", "-t", "green")[0] == 1

    _, out, _ = run("--profile", "work", "config")
    assert out.splitlines()[0] == ("settings (profile work: no config.json of its own; "
                                   "other keys from the built-in defaults):")
    assert out.splitlines()[-2] == f"index ({data / 'profiles' / 'work' / 'index.db'}):"
    assert run("--profile", "work", "categories")[1].splitlines()[0] == f"categories ({config / 'categories.json'}):"
    # an explicit --db still overrides the profile's index
    assert "images     0 " in run("--profile", "work", "--db", data / "other.db", "stats")[1]


def test_cli_profiles_works_while_the_selected_profile_or_a_config_is_unusable(run, dirs, monkeypatch):
    """`profiles` is how to see what there is and make what is missing: it must not need the
    selected profile, nor a readable config.json."""
    config, data = dirs
    monkeypatch.setenv("SHOTSEARCH_PROFILE", "gone")
    code, out, err = run("profiles")
    assert (code, err) == (0, "shotsearch: warning: no profile 'gone'; there is: default\n")
    assert out.splitlines()[1] == f"  default             0 images  {data / 'index.db'}"  # none marked current
    assert run("profiles", "--create", "gone")[0] == 0 and list_profiles() == ["gone"]
    assert run("profiles")[1].splitlines()[2].startswith("* gone ")

    monkeypatch.delenv("SHOTSEARCH_PROFILE")
    (config / "config.json").write_text("{broken")
    code, out, _ = run("profiles")
    assert code == 0 and out.splitlines()[1].startswith("* default             ? images  (")
    assert run("profiles", "--create", "home")[0] == 0 and list_profiles() == ["gone", "home"]
    assert run("stats")[0] == 2  # a command that needs the index still says what is wrong


def test_cli_errors_for_profiles(run, dirs):
    assert run("--profile", "nope", "stats") == (2, "", "shotsearch: error: no profile 'nope'; there is: default\n")
    code, _, err = run("index")
    assert code == 2 and err == (
        f'shotsearch: error: give the folders to index, or list them as "folders" in {dirs[0] / "config.json"}\n')
