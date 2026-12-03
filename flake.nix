{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs";
    flake-utils.url = "github:numtide/flake-utils";

    # packages built from uv.lock (package-uv.nix)
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    inputs:
    inputs.flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = inputs.nixpkgs.legacyPackages.${system};
        python = pkgs.python313;
        workspace = inputs.uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };
        shotsearch-uv = pkgs.callPackage ./package-uv.nix {
          inherit python workspace;
          inherit (inputs) pyproject-nix pyproject-build-systems;
        };
      in
      {
        # `nix build`, `nix run . -- gui`: from nixpkgs' Python packages (package.nix), or from
        # uv.lock (package-uv.nix), with the CPU or the ROCm torch
        packages = rec {
          shotsearch = python.pkgs.callPackage ./package.nix { };
          default = shotsearch;
          inherit shotsearch-uv;
          shotsearch-uv-rocm = shotsearch-uv.override { torchExtra = "rocm"; };
        };

        # package.nix runs the tests while building; the uv.lock build runs them here
        checks.shotsearch-uv-tests = shotsearch-uv.tests.pytest;

        # Dev shell for shotsearch on NixOS: uv manages the Python deps (uv.lock),
        # Nix provides the interpreter plus the native libraries the PyPI wheels
        # (torch, onnxruntime, opencv-python-headless, numpy) are linked against.
        # If you already use programs.nix-ld, LD_LIBRARY_PATH isn't needed.
        devShells.default = pkgs.mkShell {
          nativeBuildInputs = with pkgs; [
            python
            uv
            fzf
            chafa
            kitty # the system's kitty fails under LD_LIBRARY_PATH below (a glibc version mismatch)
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
