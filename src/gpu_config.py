"""Built with qwen 3.5 9B + composer 2.5
"""

from __future__ import annotations

import functools
import os
import shutil
import warnings
from contextlib import contextmanager
from typing import Literal

Backend = Literal["cpu", "intel", "nvidia", "amd"]

_CONFIGURED = False
_ACTIVE_BACKEND: Backend = "cpu"


def _env_backend() -> str:
    return os.environ.get("ML_ACCEL_BACKEND", "auto").strip().lower()


def _device_index() -> str:
    return os.environ.get("ML_ACCEL_DEVICE", "0").strip()


def _detect_nvidia() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        return False
    if shutil.which("nvidia-smi"):
        return True
    return os.path.exists("/dev/nvidia0")


def _detect_amd() -> bool:
    if shutil.which("rocm-smi"):
        return True
    return os.path.exists("/dev/kfd")


def _detect_intel_gpu() -> bool:
    try:
        import dpctl

        return any("gpu" in str(device.name).lower() for device in dpctl.get_devices())
    except Exception:
        return False


def detect_backend() -> Backend:
    override = _env_backend()
    aliases = {
        "gpu": "nvidia",
        "cuda": "nvidia",
        "rocm": "amd",
        "hip": "amd",
        "oneapi": "intel",
        "sycl": "intel",
    }
    if override in aliases:
        override = aliases[override]
    if override not in ("", "auto"):
        if override in ("cpu", "intel", "nvidia", "amd"):
            return override  # type: ignore[return-value]
        raise ValueError(
            f"Unknown ML_ACCEL_BACKEND={override!r}. "
            "Use auto, cpu, intel, nvidia, or amd."
        )

    if _detect_nvidia():
        return "nvidia"
    if _detect_amd():
        return "amd"
    if _detect_intel_gpu():
        return "intel"
    return "cpu"


def _enable_sklearn_cpu() -> None:
    from sklearnex import patch_sklearn

    patch_sklearn()


def _enable_sklearn_intel() -> None:
    _enable_sklearn_cpu()


def _enable_cuml_accel() -> bool:
    try:
        from cuml.accel import install

        install()
        return True
    except ImportError:
        return False


def enable_acceleration() -> Backend:
    """Configure the best available backend before importing sklearn."""
    global _CONFIGURED, _ACTIVE_BACKEND
    if _CONFIGURED:
        return _ACTIVE_BACKEND

    backend = detect_backend()
    _ACTIVE_BACKEND = backend

    if backend == "nvidia" and _enable_cuml_accel():
        pass
    elif backend == "amd" and _enable_cuml_accel():
        pass
    elif backend in ("nvidia", "amd"):
        warnings.warn(
            f"ML_ACCEL_BACKEND={backend!r} but cuml is not installed; "
            "falling back to CPU sklearnex.",
            stacklevel=2,
        )
        _enable_sklearn_cpu()
        _ACTIVE_BACKEND = "cpu"
    elif backend == "intel":
        _enable_sklearn_intel()
    else:
        _enable_sklearn_cpu()

    _CONFIGURED = True
    return _ACTIVE_BACKEND


@contextmanager
def _sklearn_execution_context():
    if _ACTIVE_BACKEND == "intel":
        from sklearnex import config_context

        target = os.environ.get(
            "SKLEARNEX_TARGET_OFFLOAD", f"gpu:{_device_index()}"
        ).strip()
        if target.lower() in {"", "cpu", "none", "off", "0", "false"}:
            yield
            return
        with config_context(
            target_offload=target,
            allow_fallback_to_host=True,
        ):
            yield
    else:
        yield


def gpu_optimize(func):
    """Decorator for sklearn-heavy methods; picks backend from the environment."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        enable_acceleration()
        with _sklearn_execution_context():
            return func(*args, **kwargs)

    return wrapper


# Backwards-compatible alias used by cattle_classifier.
enable_sklearn_extensions = enable_acceleration
