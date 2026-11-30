"""Tests for the fused squared-distance kernel wiring.

The kernel is an optional, per-machine artifact: the parity and fit tests
skip when CUDA is unavailable or the artifact is not built (``python -m
emaopt.kernels.build --backend sqdist``). The fit itself never depends on
the kernel -- it falls back to the torch broadcast -- so the suite stays
green on a machine without the artifact.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from emaopt import emeans_gpu_fit
from emaopt.kernels import sqdist

CUDA = torch.cuda.is_available()


def _reset_loader_cache():
    sqdist._probed = False
    sqdist._lib = None
    sqdist._cuda = None
    sqdist._fn = None
    sqdist._error = ""
    sqdist._info = {}


@pytest.fixture()
def _fresh_loader(monkeypatch):
    """Reset the loader's cached probe so env changes take effect."""
    _reset_loader_cache()
    yield
    monkeypatch.delenv("EMAOPT_SQDIST", raising=False)
    monkeypatch.delenv("EMAOPT_SQDIST_KERNEL_PATH", raising=False)
    _reset_loader_cache()


def _needs_kernel():
    if not CUDA:
        pytest.skip("needs CUDA")
    if not sqdist.available():
        pytest.skip("sqdist artifact not built; run "
                    "`python -m emaopt.kernels.build --backend sqdist`")


@pytest.mark.parametrize("n,d", [
    (1, 1), (1, 128), (255, 3), (256, 3), (257, 3),
    (1000, 128), (8192, 64), (20000, 128),
])
def test_parity_vs_torch_broadcast(n, d, monkeypatch):
    _needs_kernel()
    # Exercise the kernel below the work gate too.
    monkeypatch.setenv("EMAOPT_SQDIST_WORK_GATE", "0")
    rng = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(n, d, device="cuda", dtype=torch.float32, generator=rng)
    c = torch.randn(d, device="cuda", dtype=torch.float32, generator=rng)
    got = sqdist.sqdist_rows(x, c)
    assert got is not None
    ref = torch.sum((x - c) ** 2, dim=1)
    torch.cuda.synchronize()
    rel = ((got - ref).abs() / ref.clamp_min(1e-6)).max().item()
    assert rel <= 1e-5


def test_work_gate_falls_back_below_floor(_fresh_loader, monkeypatch):
    _needs_kernel()
    rng = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(1000, 128, device="cuda", dtype=torch.float32, generator=rng)
    c = torch.randn(128, device="cuda", dtype=torch.float32, generator=rng)
    assert sqdist.sqdist_rows(x, c) is None
    monkeypatch.setenv("EMAOPT_SQDIST_WORK_GATE", "0")
    _reset_loader_cache()
    got = sqdist.sqdist_rows(x, c)
    assert got is not None
    ref = torch.sum((x - c) ** 2, dim=1)
    torch.cuda.synchronize()
    rel = ((got - ref).abs() / ref.clamp_min(1e-6)).max().item()
    assert rel <= 1e-5


def test_wrong_dtype_or_device_falls_back():
    _needs_kernel()
    rng = torch.Generator(device="cuda").manual_seed(0)
    # Above the work gate, so only the dtype/device checks can return None.
    n = 20000
    x64 = torch.randn(n, 8, device="cuda", dtype=torch.float64, generator=rng)
    c64 = torch.randn(8, device="cuda", dtype=torch.float64, generator=rng)
    assert sqdist.sqdist_rows(x64, c64) is None
    x16 = torch.randn(n, 8, device="cuda", dtype=torch.float16, generator=rng)
    c16 = torch.randn(8, device="cuda", dtype=torch.float16, generator=rng)
    assert sqdist.sqdist_rows(x16, c16) is None
    xcpu = torch.randn(n, 8, dtype=torch.float32)
    ccpu = torch.randn(8, dtype=torch.float32)
    assert sqdist.sqdist_rows(xcpu, ccpu) is None


def test_disabled_env_forces_torch_path(_fresh_loader, monkeypatch):
    monkeypatch.setenv("EMAOPT_SQDIST", "0")
    assert sqdist.available() is False
    assert "disabled" in sqdist.status()["error"]
    rng = torch.Generator(device="cuda").manual_seed(0) if CUDA else None
    if not CUDA:
        pytest.skip("needs CUDA")
    x = torch.randn(100, 8, device="cuda", dtype=torch.float32, generator=rng)
    c = torch.randn(8, device="cuda", dtype=torch.float32, generator=rng)
    assert sqdist.sqdist_rows(x, c) is None


def test_fit_matches_torch_path():
    _needs_kernel()
    rng = np.random.default_rng(0)
    k, d = 6, 8
    centers = rng.normal(scale=6.0, size=(k, d))
    # 21,000 rows: above the work gate, so the "on" run really uses the kernel.
    x = np.vstack([rng.normal(loc=c, scale=0.4, size=(3500, d))
                   for c in centers]).astype(np.float32)
    # Pin that the "on" run really takes the kernel path: a silent fallback
    # would still agree with the torch path and pass the assertions below.
    calls: list[bool] = []
    orig = sqdist.sqdist_rows

    def counting(x_t, c_t):
        out = orig(x_t, c_t)
        calls.append(out is not None)
        return out

    sqdist.sqdist_rows = counting
    try:
        on = emeans_gpu_fit(x, k, nepochs=3, device="cuda", seed=0)
    finally:
        sqdist.sqdist_rows = orig
    # 1 initial closest call + (k-1) loop calls, every one on the kernel.
    assert len(calls) == k and all(calls)
    # Same fit with the kernel disabled must agree at this small shape:
    # the init distances agree to ~1e-6 relative, so the same draws pick
    # the same centroids. (At large k the greedy init is chaotically
    # sensitive -- a flipped draw diverges the trajectory -- and the
    # kernel-on/off objective gap sits inside the seed-to-seed spread,
    # measured 4.17-4.50 across seeds 0-2 at 100k x 128 / k=5000.)
    os.environ["EMAOPT_SQDIST"] = "0"
    _reset_loader_cache()
    try:
        off = emeans_gpu_fit(x, k, nepochs=3, device="cuda", seed=0)
    finally:
        del os.environ["EMAOPT_SQDIST"]
        _reset_loader_cache()
    assert abs(on.objective - off.objective) <= 1e-3 * max(1.0, abs(off.objective))
    assert np.allclose(on.centroids, off.centroids, rtol=1e-4, atol=1e-4)


def test_loader_before_any_tensor():
    """The loader establishes the CUDA context itself (regression test).

    Loading the driver module before any CUDA context exists fails with
    CUDA_ERROR_INVALID_CONTEXT; the loader must init torch CUDA first.
    Runs in a fresh process so no tensor exists yet.
    """
    if not CUDA:
        pytest.skip("needs CUDA")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import torch;"
        "from emaopt.kernels import sqdist;"
        "assert sqdist.available(), sqdist.status();"
        "x = torch.randn(20000, 3, device='cuda', dtype=torch.float32);"
        "c = torch.randn(3, device='cuda', dtype=torch.float32);"
        "out = sqdist.sqdist_rows(x, c);"
        "assert out is not None;"
        "ref = torch.sum((x - c) ** 2, dim=1);"
        "torch.cuda.synchronize();"
        "rel = ((out - ref).abs() / ref.clamp_min(1e-6)).max().item();"
        "assert rel <= 1e-5, rel;"
        "print('CONTEXT-FIRST-OK')"
    )
    env = dict(os.environ)
    # Worktree root: the directory containing the emaopt/ package.
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(sqdist.__file__))))
    # Do not inherit a leaked EMAOPT_SQDIST* setting from the parent process.
    for key in ("EMAOPT_SQDIST", "EMAOPT_SQDIST_KERNEL_PATH",
                "EMAOPT_SQDIST_WORK_GATE"):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-c", code, env["PYTHONPATH"]],
        capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CONTEXT-FIRST-OK" in proc.stdout
