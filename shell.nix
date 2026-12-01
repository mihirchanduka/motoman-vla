{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

let
  runtimeLibs = with pkgs; [
    stdenv.cc.cc.lib
    zlib
    libglvnd
    glfw
    libx11
    libxext
    libxrender
    libxi
    libxrandr
    libxcursor
    libxinerama
    libxkbcommon
    wayland
    glib
    ffmpeg_7.lib
    expat
    fontconfig
    freetype
  ];
in
pkgs.mkShell {
  name = "motoman-vla";

  packages = with pkgs; [
    uv
    python311
    ffmpeg_7
    git
  ];

  LD_LIBRARY_PATH = "/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath runtimeLibs}";
  __EGL_VENDOR_LIBRARY_DIRS = "/run/opengl-driver/share/glvnd/egl_vendor.d";

  MUJOCO_GL = "egl";
  PYOPENGL_PLATFORM = "egl";

  PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True";
  TOKENIZERS_PARALLELISM = "false";
  TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";

  UV_PYTHON = "${pkgs.python311}/bin/python3.11";
  UV_PYTHON_DOWNLOADS = "never";

  shellHook = ''
    export HF_HOME="''${HF_HOME:-$HOME/.cache/huggingface}"
    uv sync --quiet || echo "[motoman-vla] uv sync failed" >&2
    source .venv/bin/activate
    export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
    echo "[motoman-vla] python: $(python --version)  MUJOCO_GL=$MUJOCO_GL"
  '';
}
