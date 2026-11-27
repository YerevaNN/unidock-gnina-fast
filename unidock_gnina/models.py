"""Download and verify official pretrained GNINA v1.3.3 3D-CNN TorchScript models.

All 3 models are loaded verbatim from the official GNINA v1.3.3 release
(https://github.com/gnina/gnina/tree/v1.3.3/gninasrc/lib/models) without any
weight modification or retraining.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from typing import Iterable

GNINA_VERSION = "v1.3.3"
GNINA_RAW_BASE_URL = (
    f"https://raw.githubusercontent.com/gnina/gnina/{GNINA_VERSION}/gninasrc/lib/models"
)

# Default 3-model ensemble averaged by GNINA v1.3.3 (`--cnn default`).
DEFAULT_MODELS: list[str] = [
    "dense_1.3.pt",
    "dense_1.3_PT_KD_3.pt",
    "crossdock_default2018_KD_4.pt",
]

# SHA-256 digests of the official GNINA v1.3.3 TorchScript model weights.
MODEL_SHA256: dict[str, str] = {
    "dense_1.3.pt": "2fc61b1f75d5d79b0874d3f3fdb15c7eb2806e09e22f22d83b4f38ec6787d7b3",
    "dense_1.3_PT_KD_3.pt": "87480e37828480b4c0a3eda41d5ca82e9a8f9e3ad48cbbfe83807f67a6046bc7",
    "crossdock_default2018_KD_4.pt": "9f125b93875c78540558d9909e961e0dce1a38ff35feda5cdf3bb4e09686f68e",
}


def get_cache_dir() -> str:
    """Return the cache directory for downloaded weights, maps, and compiled helpers."""
    cache_dir = os.environ.get(
        "UNIDOCK_GNINA_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "unidock_gnina_fast"),
    )
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_gnina_models(
    model_names: Iterable[str] | None = None,
    models_dir: str | None = None,
    verify_sha256: bool = True,
) -> dict[str, str]:
    """Ensure the requested official GNINA v1.3.3 `.pt` models exist locally.

    Lookup order:
      1. Explicit `models_dir` argument (if provided)
      2. `GNINA_MODELS_DIR` environment variable (if set)
      3. `<cache_dir>/models/` (auto-downloaded from github.com/gnina/gnina@v1.3.3)
    """
    names = list(model_names) if model_names is not None else list(DEFAULT_MODELS)
    env_dir = os.environ.get("GNINA_MODELS_DIR", "").strip() or None
    target_dir = models_dir or env_dir or os.path.join(get_cache_dir(), "models")
    os.makedirs(target_dir, exist_ok=True)

    resolved: dict[str, str] = {}
    for mname in names:
        path = os.path.join(target_dir, mname)
        if not os.path.isfile(path):
            if models_dir or env_dir:
                raise FileNotFoundError(
                    f"GNINA model '{mname}' not found in '{target_dir}'. "
                    f"Either place official GNINA {GNINA_VERSION} .pt files there or unset "
                    f"--models-dir / GNINA_MODELS_DIR to auto-download."
                )
            url = f"{GNINA_RAW_BASE_URL}/{mname}"
            tmp_path = f"{path}.tmp.{os.getpid()}"
            print(f"[unidock-gnina] Downloading official GNINA {GNINA_VERSION} model: {mname} ...", flush=True)
            try:
                urllib.request.urlretrieve(url, tmp_path)
                os.replace(tmp_path, path)
            except Exception as exc:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise RuntimeError(
                    f"Failed to download {url}. On offline HPC nodes, pre-download the 3 GNINA "
                    f"{GNINA_VERSION} models and pass --models-dir."
                ) from exc

        if verify_sha256 and mname in MODEL_SHA256:
            got = _sha256_file(path)
            exp = MODEL_SHA256[mname]
            if got != exp:
                raise ValueError(
                    f"SHA-256 mismatch for {path}: got {got}, expected {exp} "
                    f"(official GNINA {GNINA_VERSION})."
                )
        resolved[mname] = path
    return resolved
