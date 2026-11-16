# Dev shell for shotsearch on NixOS: uv manages the Python deps (uv.lock),
# Nix provides the interpreter plus the native libraries the PyPI wheels
# (torch, onnxruntime, opencv-headless, numpy) are linked against.
# Untested sketch. If you already use programs.nix-ld, LD_LIBRARY_PATH isn't needed.
{ pkgs ? import <nixpkgs> { } }:
let
  python = pkgs.python312;
in
pkgs.mkShell {
  packages = [ python pkgs.uv pkgs.fzf pkgs.chafa ];

  env = {
    UV_PYTHON = "${python}/bin/python";
    UV_PYTHON_DOWNLOADS = "never"; # use the Nix interpreter, not a downloaded one
    LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
      pkgs.stdenv.cc.cc.lib # libstdc++
      pkgs.zlib
      pkgs.glib # opencv
      pkgs.libGL
    ];
  };

  shellHook = ''
    uv sync --quiet
    source .venv/bin/activate
  '';
}
