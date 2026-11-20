{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    # the value of outputs should be a function, it's possible to use formal arguments (`{ nixpkgs, flake-utils}:`) or a lambda function `inputs:`
    inputs:
    inputs.flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = inputs.nixpkgs.legacyPackages.${system};
        python = pkgs.python313;
      in
      {
        # Dev shell for shotsearch on NixOS: uv manages the Python deps (uv.lock),
        # Nix provides the interpreter plus the native libraries the PyPI wheels
        # (torch, onnxruntime, opencv-headless, numpy) are linked against.
        # Untested sketch. If you already use programs.nix-ld, LD_LIBRARY_PATH isn't needed.
        devShell = pkgs.mkShell {
          nativeBuildInputs = with pkgs; [
            python
            uv
            fzf
            chafa
            kitty
          ];
          shellHook = ''
            # Put Python's version in `.python-version`.
            # uv uses `.python-version` to choose the python version it'll use.
            # Letting uv manage the python installation won't work on nixos because it'll download an unpatched executable
            # The unpatched executable should work if `programs.nix-ld.enable` is enabled in the nixos config
            # https://docs.astral.sh/uv/concepts/python-versions/#requesting-a-version
            python --version | cut --delimiter=' ' --fields=2 > .python-version

            # Init things but don't update deps.
            # torch: the CPU build, or `SHOTSEARCH_TORCH=rocm nix develop` for the ROCm (AMD GPU) one.
            uv sync --frozen --extra "''${SHOTSEARCH_TORCH:-cpu}"
            source ".venv/bin/activate"
          '';
          env = {
            # Don't update deps without explicit `uv sync`
            UV_NO_SYNC = "1";
            # The .python-version above could be removed in favor of these but leaving it be could improve compatibility with non nix users
            UV_PYTHON = python.interpreter;
            UV_PYTHON_DOWNLOADS = "never";
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib # libstdc++
              pkgs.zlib
              pkgs.glib # opencv
              pkgs.libGL
              # Qt 6 from the PySide6 wheel (`shotsearch gui`, GUI tests)
              pkgs.zstd
              pkgs.dbus
              pkgs.fontconfig
              pkgs.freetype
              pkgs.libxkbcommon
              pkgs.wayland # native Wayland platform plugin
              # xcb platform plugin, the fallback under X11/XWayland
              pkgs.libx11
              pkgs.libxcb
              pkgs.libxcb-util
              pkgs.libxcb-wm
              pkgs.libxcb-image
              pkgs.libxcb-keysyms
              pkgs.libxcb-render-util
              pkgs.libxcb-cursor
            ];
          };
        };
      }
    );
}
