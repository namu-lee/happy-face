# Repository Guidelines

## Project Structure & Module Organization

This repository implements a DeepX camera pipeline that makes detected faces appear happier and renders a side-by-side before/after video. The active entry point is `src/main.py`. `scripts/run.sh` wraps the DeepX runtime Python path and default runtime options. Model artifacts live under `models/face_detection`, `models/face_landmark_detection`, and `models/expression_recognition`. Project notes and model rationale live in `docs/`, with the concise user-facing overview in `README.md`.

## Build, Test, and Development Commands

- `./scripts/run.sh --camera /dev/video0 --output /tmp/happy_cam.avi --no-window --show-debug`: run the camera pipeline with repository defaults.
- `/home/orangepi/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python src/main.py --image <image> --output /tmp/out.jpg --no-window --show-debug`: run an image-mode smoke test.
- `python3 -m py_compile src/main.py`: check Python syntax without requiring DeepX hardware.
- `./scripts/run.sh --profile-timing --profile-threshold-ms 80`: print slow-frame timing diagnostics.
- `python3 scripts/download_models.py --model <name>` and `python3 scripts/compile_deepx_models.py --model <name>`: legacy helpers for ONNX download/DXNN compilation.

## Coding Style & Naming Conventions

Use Python 3 with 4-space indentation. Follow existing naming: constants in `UPPER_SNAKE_CASE`, dataclasses in `PascalCase`, functions and variables in `snake_case`, and CLI flags in kebab case such as `--fixed-strength`. Prefer `pathlib.Path`, explicit `argparse` options, and small helper functions for preprocessing/postprocessing steps.

## Testing Guidelines

There is no formal test suite yet. For code changes, run `python3 -m py_compile src/main.py`. For behavior changes, run image-mode smoke tests first, then camera tests if `/dev/video0` is free. Save visual outputs under `/tmp`, not the repository. If tests are added, place them under `tests/` and name files `test_<feature>.py`.

## Commit & Pull Request Guidelines

Git history uses short imperative messages such as `Add gitignore`; keep that style. Pull requests should include a concise summary, commands run, affected model paths, and screenshots or output paths for visual changes. Note hardware assumptions, camera device paths, DeepX runtime paths, and any DXNN model requirements.

## Security & Configuration Tips

Do not commit local virtual environments, generated videos, `__pycache__`, temporary autotune outputs, or machine-specific credentials. Large model binaries should only be committed intentionally when needed for reproducible device execution.
