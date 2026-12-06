# shotsearch built from nixpkgs' Python packages, not from uv.lock: versions follow the flake's
# nixpkgs. Called from flake.nix with `python.pkgs.callPackage`.
#
# torch is nixpkgs' CPU build. For an AMD GPU: `.override { torch = python.pkgs.torchWithRocm; }`,
# which the binary cache doesn't have, so torch is compiled from source (hours); shotsearch-uv-rocm
# (package-uv.nix) uses PyTorch's prebuilt wheel instead.
{
  lib,
  buildPythonApplication,
  fetchFromGitHub,
  qt6,
  fzf,
  chafa,

  uv-build,

  numpy,
  pillow,
  pillow-heif,
  rapidocr,
  opencv-python,
  opencv-python-headless,
  onnxruntime,
  transformers,
  sentencepiece,
  torch,
  av,

  pyside6,
  textual,
  textual-image,

  pytestCheckHook,
  pytest-qt,

  withGui ? true,
  withTui ? true,
}:
let
  # pyproject.toml asks for 3.10: shotsearch reads the model list in default_models.yaml, which 3.10
  # added, and 3.10 sizes images for detection differently. Its default models are byte for byte the
  # ones nixpkgs' rapidocr already bundles, so only the source changes.
  rapidocr' = rapidocr.overridePythonAttrs (old: {
    version = "3.10.0";
    src = fetchFromGitHub {
      owner = "RapidAI";
      repo = "RapidOCR";
      tag = "v3.10.0";
      hash = "sha256-2q2Q9VXPifriML0qyftUde3kqRDawktYrvwBDNiSmZ4=";
    };
    env = (old.env or { }) // {
      SETUPTOOLS_SCM_PRETEND_VERSION = "3.10.0";
    };
    # 3.10 requires opencv-python-headless instead of opencv-python
    dependencies = lib.remove opencv-python old.dependencies ++ [ opencv-python-headless ];
  });

  guiDeps = [ pyside6 ];
  tuiDeps = [
    textual
    textual-image
  ];
in
buildPythonApplication {
  pname = "shotsearch";
  inherit ((lib.importTOML ./pyproject.toml).project) version;
  pyproject = true;

  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./LICENSE
      ./pyproject.toml
      ./README.md
      ./src
      ./tests
    ];
  };

  build-system = [ uv-build ];

  dependencies = [
    numpy
    pillow
    pillow-heif
    rapidocr'
    onnxruntime
    transformers
    sentencepiece
    torch
    av
  ]
  ++ lib.optionals withGui guiDeps
  ++ lib.optionals withTui tuiDeps;

  nativeBuildInputs = lib.optionals withGui [ qt6.wrapQtAppsHook ];
  # Qt's platform plugins, Wayland's included, come from qtbase
  buildInputs = lib.optionals withGui [ qt6.qtbase ];

  # Wrap the Python entry point once, with Qt's variables added to the Python wrapper's
  dontWrapQtApps = true;
  makeWrapperArgs = [
    # `pick`: fzf, with image previews drawn by chafa
    "--prefix"
    "PATH"
    ":"
    (lib.makeBinPath [
      fzf
      chafa
    ])
  ];
  preFixup = lib.optionalString withGui ''
    makeWrapperArgs+=("''${qtWrapperArgs[@]}")
  '';

  nativeCheckInputs = [
    pytestCheckHook
    pytest-qt
  ]
  # The GUI and TUI tests run even when the package is built without them
  ++ guiDeps
  ++ tuiDeps;

  preCheck = ''
    export HOME=$(mktemp -d)
  '';

  pythonImportsCheck = [ "shotsearch" ];

  meta = {
    description = "OCR and semantic search and categorisation for screenshots and memes";
    homepage = "https://github.com/Artturin/shotsearch";
    license = lib.licenses.mit;
    mainProgram = "shotsearch";
    platforms = lib.platforms.linux;
  };
}
