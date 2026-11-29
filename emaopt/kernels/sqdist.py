"""Fused squared-distance kernel for the greedy k-means++ init.

``emaopt/gpu_emeans.py``'s init pass spends ~1s of a ~2.5s fit at 100k x 128 /
k=5000 on a per-centroid broadcast ``torch.sum((x - c) ** 2, dim=1)``. This
module loads the fused kernel ``kernels/gpu_sqdist_fused.cu`` (built by
``python -m emaopt.kernels.build --backend sqdist`` into
``kernels/libsqdist_fused.so``) and launches it through the CUDA driver API,
computing ``O[i] = sum_j (x[i,j] - c[j]) ** 2`` one thread per row, fp32.

Two rules the loader is built around:

* Context first. The driver module load fails with
  CUDA_ERROR_INVALID_CONTEXT when no CUDA context exists yet, so the loader
  initialises torch's CUDA context before touching the driver.
* Absence is not an error. :func:`available` is ``False`` and the caller
  keeps the torch path; ``EMAOPT_SQDIST=0`` (or ``off``/``false``/``no``)
  opts out even when the artifact is built. ``EMAOPT_SQDIST_KERNEL_PATH``
  points the loader at an artifact built elsewhere.
* Work gate. The kernel launch costs ~15us against the torch broadcast's
  ~11us, so below the gate the torch path is faster: measured on the RTX
  4090 at d=128, the kernel loses at n=100..8192 (0.72-0.89x), wins at
  n=16384 (1.13x), 32768 (1.85x) and 65536+ (3.3-3.7x). :data:`WORK_GATE`
  is the floor (16384 rows); ``EMAOPT_SQDIST_WORK_GATE`` overrides it.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

__all__ = ["available", "status", "sqdist_rows", "enabled"]

_LIB_NAME = "libsqdist_fused.so"
_KERNEL_DIR = Path(__file__).resolve().parent

_lib: Any = None
_cuda: Any = None
_fn: Any = None
_error: str = ""
_probed: bool = False
_info: dict[str, Any] = {}

_DISABLED = {"0", "off", "false", "no"}

#: Rows below which a fused call is not worth it (see the module
#: docstring for the measured crossover). The override remains for
#: a machine that wants a different floor.
WORK_GATE = 16384


def enabled() -> bool:
    """Whether the caller allows the fused kernel (``EMAOPT_SQDIST``)."""
    return os.environ.get("EMAOPT_SQDIST", "").strip().lower() not in _DISABLED


def _work_gate() -> int:
    """Row floor for the fused path, from ``EMAOPT_SQDIST_WORK_GATE``."""
    try:
        return int(os.environ.get("EMAOPT_SQDIST_WORK_GATE", WORK_GATE))
    except ValueError:
        return WORK_GATE


def _candidate_path() -> Path:
    override = os.environ.get("EMAOPT_SQDIST_KERNEL_PATH")
    return Path(override) if override else _KERNEL_DIR / _LIB_NAME


def _launch(x_ptr: int, c_ptr: int, out_ptr: int, n: int, d: int,
            stream: int) -> int:
    """Launch the kernel; returns the CUresult (0 is CUDA_SUCCESS)."""
    grid = max(1, (n + 255) // 256)
    vals = (ctypes.c_uint64(x_ptr), ctypes.c_uint64(c_ptr),
            ctypes.c_uint64(out_ptr), ctypes.c_uint64(n),
            ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(d))
    params = (ctypes.c_void_p * 7)(
        *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
    return _cuda.cuLaunchKernel(_fn, grid, 1, 1, 256, 1, 1, 0,
                                ctypes.c_void_p(stream), params, None)


def _load() -> bool:
    """Load and probe the artifact once; False with ``status()['error']`` set."""
    global _lib, _cuda, _fn, _error, _probed, _info
    if _probed:
        return _fn is not None
    _probed = True
    if not enabled():
        _error = "disabled by EMAOPT_SQDIST"
        return False
    path = _candidate_path()
    if not path.exists():
        _error = (f"{path.name} is not built; run "
                  "`python -m emaopt.kernels.build --backend sqdist`")
        return False
    try:
        import torch
        torch.cuda.init()
        # init() alone does not create a primary context; an allocation does.
        # Without it the module load below fails with CUDA_ERROR_INVALID_CONTEXT.
        torch.zeros(1, device="cuda")
    except Exception as exc:            # pragma: no cover - no CUDA at all
        _error = f"torch CUDA unavailable: {exc}"
        return False
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:              # pragma: no cover - no driver
        _error = f"could not load libcuda: {exc}"
        return False
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:              # pragma: no cover - depends on the host
        _error = f"could not load {path.name}: {exc}"
        return False
    lib.sqdist_fused_load.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    lib.sqdist_fused_load.restype = ctypes.c_int
    cuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    cuda.cuLaunchKernel.restype = ctypes.c_int
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    r = lib.sqdist_fused_load(ctypes.byref(mod), ctypes.byref(fn))
    if r != 0:
        _error = f"sqdist_fused_load failed: CUresult {r}"
        return False
    _lib, _cuda, _fn = lib, cuda, fn
    # Probe with a real launch rather than trusting the file.
    x = torch.zeros(1, 1, device="cuda", dtype=torch.float32)
    c = torch.zeros(1, device="cuda", dtype=torch.float32)
    out = torch.empty(1, device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    r = _launch(x.data_ptr(), c.data_ptr(), out.data_ptr(), 1, 1, stream)
    if r != 0:
        _lib, _cuda, _fn = None, None, None
        _error = f"probe launch failed: CUresult {r}"
        return False
    torch.cuda.synchronize()
    if out.item() != 0.0:
        _lib, _cuda, _fn = None, None, None
        _error = f"probe returned {out.item()}, expected 0.0"
        return False
    _info = {"path": str(path)}
    return True


def available() -> bool:
    """Whether the fused kernel loaded and passed its probe launch."""
    return _load()


def status() -> dict[str, Any]:
    """Load state: ``available``, ``path``, and ``error`` when unavailable."""
    ok = _load()
    return {"available": ok, "path": _info.get("path", str(_candidate_path())),
            "error": "" if ok else _error}


def sqdist_rows(x, c):
    """``O[i] = sum_j (x[i,j] - c[j]) ** 2`` on fp32 CUDA tensors.

    Returns a new float32 CUDA tensor, or ``None`` when the kernel is
    unavailable, the inputs are not float32 CUDA tensors, or the row count
    is below the work gate (the caller keeps the torch path). Raises
    ``RuntimeError`` if a loaded kernel fails to launch.
    """
    import torch

    if not _load():
        return None
    if (not x.is_cuda or not c.is_cuda
            or x.dtype is not torch.float32 or c.dtype is not torch.float32
            or x.dim() != 2 or c.dim() != 1 or x.shape[1] != c.shape[0]):
        return None
    if x.shape[0] < _work_gate():
        return None
    x = x.contiguous()
    c = c.contiguous()
    n, d = x.shape
    out = torch.empty(n, device=x.device, dtype=torch.float32)
    if n == 0:
        return out
    stream = torch.cuda.current_stream().cuda_stream
    r = _launch(x.data_ptr(), c.data_ptr(), out.data_ptr(), n, d, stream)
    if r != 0:
        raise RuntimeError(f"sqdist launch failed: CUresult {r}")
    return out
