# shotsearch built from uv.lock with uv2nix: the versions `uv sync` and CI install, from PyPI's and
# PyTorch's wheels. `torchExtra` picks torch's extra, "cpu" or "rocm"; the GUI and TUI are always in.
# Called from flake.nix. package.nix builds it from nixpkgs' Python packages instead.
{
  lib,
  callPackage,
  callPackages,
  makeWrapper,
  runCommand,
  python,
  fzf,
  chafa,

  # Qt, from the PySide6 wheel
  zstd,
  dbus,
  fontconfig,
  freetype,
  libxkbcommon,
  wayland,
  libxcb-cursor,
  libxcb-wm,
  libxcb-image,
  libxcb-keysyms,
  libxcb-render-util,
  libxcb-util,
  brotli,
  krb5,
  libdrm,
  libgbm,

  # the ROCm torch and triton wheels
  bzip2,
  xz,
  zlib,

  workspace,
  pyproject-nix,
  pyproject-build-systems,

  torchExtra ? "cpu", # not `torch`: callPackage would fill that from pkgs.torch
}:
let
  spec = {
    shotsearch = [
      torchExtra
      "gui"
      "tui"
    ];
  };
  # the test suite also needs the lock's `dev` group (pytest, pytest-qt)
  testSpec = {
    shotsearch = spec.shotsearch ++ [ "dev" ];
  };

  # The lock's two torch builds conflict, so the overlay has to know which extras are wanted
  overlay = workspace.mkPyprojectOverlay {
    sourcePreference = "wheel";
    dependencies = testSpec;
  };

  # libraries the ROCm wheels' bundled ROCm (libelf, libdw, comgr, LLVM) expects from the system
  rocmLibs = map lib.getLib [
    bzip2
    xz
    zlib
    zstd
  ];

  # Wheels are prebuilt: autoPatchelfHook links their binaries, and the libraries a wheel expects
  # from the system are added here
  fixups =
    final: prev:
    lib.optionalAttrs (torchExtra == "rocm") {
      torch = prev.torch.overrideAttrs (old: {
        buildInputs = (old.buildInputs or [ ]) ++ rocmLibs;
      });
      triton-rocm = prev.triton-rocm.overrideAttrs (old: {
        buildInputs = (old.buildInputs or [ ]) ++ rocmLibs;
      });
    }
    // {
      shotsearch = prev.shotsearch.overrideAttrs {
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./LICENSE
            ./pyproject.toml
            ./README.md
            ./src
          ];
        };
      };

      pyside6-essentials = prev.pyside6-essentials.overrideAttrs (old: {
        buildInputs =
          (old.buildInputs or [ ])
          ++ map lib.getLib [
            zstd
            dbus
            fontconfig
            freetype
            libxkbcommon
            wayland # the native Wayland platform plugin
            # the xcb platform plugin, the fallback under X11/XWayland
            libxcb-cursor
            libxcb-wm
            libxcb-image
            libxcb-keysyms
            libxcb-render-util
            libxcb-util
            brotli # QtNetwork
            krb5 # QtNetwork
            libdrm # the eglfs and linuxfb platforms
            libgbm
          ];
        # libshiboken6, which pip would find next to PySide6 in the same site-packages
        preFixup = (old.preFixup or "") + ''
          addAutoPatchelfSearchPath ${final.shiboken6}/${python.sitePackages}/shiboken6
        '';
        # Plugins shotsearch doesn't load, for what it doesn't use
        autoPatchelfIgnoreMissingDeps = [
          "libQt6*" # Qt add-ons that PySide6-Essentials leaves out (3D, Multimedia, Pdf, WebEngine, ...)
          # SQL drivers
          "libclntsh.so.*"
          "libfbclient.so.*"
          "libmimerapi.so"
          "libmysqlclient.so.*"
          "libodbc.so.*"
          "libpq.so.*"
          # the GTK 3 platform theme
          "libgtk-3.so.*"
          "libgdk-3.so.*"
          "libgdk_pixbuf-2.0.so.*"
          "libatk-1.0.so.*"
          "libcairo.so.*"
          "libcairo-gobject.so.*"
          "libpango-1.0.so.*"
          "libpangocairo-1.0.so.*"
          "libharfbuzz.so.*"
          # printing
          "libcups.so.*"
        ];
      });
    };

  pythonSet =
    (callPackage pyproject-nix.build.packages {
      inherit python;
    }).overrideScope
      (
        lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          overlay
          fixups
        ]
      );

  inherit (callPackages pyproject-nix.build.util { }) mkApplication;

  # The tests, run against the installed package
  pytest =
    runCommand "shotsearch-uv-tests"
      {
        nativeBuildInputs = [ (pythonSet.mkVirtualEnv "shotsearch-test-env" testSpec) ];
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./pyproject.toml
            ./tests
          ];
        };
      }
      ''
        cp -r --no-preserve=mode $src/. .
        export HOME=$(mktemp -d)
        pytest -p no:cacheprovider
        touch $out
      '';
in
(mkApplication {
  venv = pythonSet.mkVirtualEnv "shotsearch-env" spec;
  package = pythonSet.shotsearch;
}).overrideAttrs
  (old: {
    nativeBuildInputs = old.nativeBuildInputs ++ [ makeWrapper ];
    # `pick`: fzf, with image previews drawn by chafa
    postFixup = ''
      wrapProgram $out/bin/shotsearch --prefix PATH : ${
        lib.makeBinPath [
          fzf
          chafa
        ]
      }
    '';
    passthru = old.passthru // {
      tests = { inherit pytest; };
    };
    meta = old.meta // {
      mainProgram = "shotsearch";
      license = lib.licenses.mit;
      platforms = lib.platforms.linux;
    };
  })
