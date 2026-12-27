"""Compare the C++ step with a separate vectorized FP64 reference."""
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

H, D = 32, 128
HERE = Path(__file__).resolve().parent


def reference(state, q, k, v, g, beta, logits):
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p, kind="stable")[:2]
    banks = np.r_[0, top + 1]
    weight = np.r_[1., p[top]][:, None, None]

    def normalized(x):
        x = x[[0, 1, 1]] * weight
        return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + 1e-6)

    query, key = normalized(q), normalized(k)
    prior = state[banks] * np.exp(g[[0, 1, 1], :, None, None])
    error = v - np.einsum("bhk,bhkv->bhv", key, prior)
    residual = beta[[0, 1, 1], :, None] * error
    state[banks] = prior + np.einsum("bhk,bhv->bhkv", key, residual)
    return np.einsum("bhk,bhkv->hv", query, state[banks]) / np.sqrt(D), banks


def check(step):
    rng = np.random.default_rng(42)
    state = np.zeros((5, H, D, D), np.float32)
    expected = state.astype(np.float64)
    out = np.empty((H, D), np.float32)
    peak_y = peak_s = 0.
    routes = [[4, 3, 0, 1], [1, 0, 3, 4], [4, 1, 3, 0], [1, 1, 1, 1],
              [1000, -900, -800, 999], [0, -7, -9, -10], [3, 4, 2, 1]]
    routes.extend(rng.normal(size=(9, 4)))
    for i, route in enumerate(routes):
        q, k = rng.standard_normal((2, 2, H, D)).astype(np.float32)
        v = rng.standard_normal((H, D)).astype(np.float32)
        g = -rng.random((2, H)).astype(np.float32)
        beta = rng.random((2, H)).astype(np.float32)
        if i == 2:
            q.fill(0)
            k.fill(0)
        if i == 5:
            q *= 0.002
            k *= 0.002
        if i == 6:
            beta.fill(0)
            g.fill(0)
        inputs = (q, k, v, g, beta, np.asarray(route, dtype=np.float32))
        y, active = reference(expected, *(x.astype(np.float64) for x in inputs))
        before = state.copy()
        out.fill(np.nan)
        step(state, *inputs, out)
        for bank in set(range(5)).difference(active):
            np.testing.assert_array_equal(state[bank], before[bank])
        np.testing.assert_allclose(state, expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(out, y, rtol=2e-5, atol=2e-6)
        peak_y = max(peak_y, np.abs(out - y).max())
        peak_s = max(peak_s, np.abs(state - expected).max())
    print(f"PASS {len(routes)} tokens, max abs error: output {peak_y:.3g}, state {peak_s:.3g}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "sse.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                        "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                        str(HERE / "sse.cpp"), "-o", str(lib)], check=True)
        fn = ctypes.CDLL(str(lib)).shinkei_step
        fn.restype = None
        fn.argtypes = [np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")] * 8
        check(fn)
