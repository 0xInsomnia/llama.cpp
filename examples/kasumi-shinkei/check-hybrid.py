"""Compare the GGML window and hybrid block against FP64 NumPy equations."""
from pathlib import Path
import subprocess
import runpy
import tempfile
import sys
import numpy as np
from check import reference

D, H, K, W, X, F = 128, 32, 8, 128, 2560, 9728
N = D * H


def rms(x, weight):
    return x * weight / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)


def rotate(x, pos):
    theta = pos / 5000000.0 ** (np.arange(0, D, 2) / D)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * np.cos(theta) - b * np.sin(theta),
                           b * np.cos(theta) + a * np.sin(theta)], axis=-1)


def attention(history, pos, q, k, v, qn, kn):
    # A chronological list instead of the native ring, with KV grouping
    # implemented by reshaping query heads. No masked/empty slots here.
    q = rotate(rms(q, qn), pos).reshape(K, H // K, D)
    history.append((rotate(rms(k, kn), pos), v))
    if len(history) > W:
        history.pop(0)
    keys, values = (np.stack(t) for t in zip(*history))
    score = np.einsum("kgd,tkd->kgt", q, keys) / np.sqrt(D)
    p = np.exp(score - score.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return np.einsum("kgt,tkd->kgd", p, values).reshape(H, D)


def seed(name):
    return sum(i * ord(c) for i, c in enumerate(name, 1))


trained = {}


def weight(name, n):
    if trained:
        return trained[name].astype(np.float64).reshape(n)
    base = {"attn.A_log": -1, "attn.dt_bias": -2}.get(name, 1)
    return base + ((seed(name) + 17 * np.arange(n)) % 31 - 15) / 64.


def linear(name, x, rows):
    if trained:
        return trained[name + ".weight"].astype(np.float64).reshape(rows, x.size) @ x.ravel()
    # Evaluate only the three nonzero coefficients in each dense fixture row.
    j = np.arange(rows)[:, None]
    a = np.arange(3)
    s = seed(name + ".weight")
    idx = (s + j * (13 + 2 * a) + 77 * a) % x.size
    coeff = ((s + 7 * j + 19 * a) % 41 - 20) / 32.
    return (x.ravel()[idx] * coeff).sum(axis=1)


def silu(x):
    return x / (1. + np.exp(-x))


def block(hidden, state, history, pos):
    x = rms(hidden, weight("attn_norm.weight", X))

    def pair(label):
        shared = linear(f"attn.sse_{label}_proj", x, N)
        low = linear(f"attn.lora_{label}_proj.0", x, D)
        routed = shared + linear(f"attn.lora_{label}_proj.1", low, N)
        return silu(np.stack([shared, routed])).reshape(2, H, D)

    v = silu(linear("attn.sse_v_proj", x, N)).reshape(H, D)
    dt = linear("attn.sse_a_proj", x, 2 * H) + weight("attn.dt_bias", 2 * H)
    g = -np.exp(weight("attn.A_log", 2 * H)) * np.logaddexp(0., dt)
    beta = 1. / (1. + np.exp(-linear("attn.sse_b_proj", x, 2 * H)))
    mem, _ = reference(state, pair("q"), pair("k"), v, g.reshape(2, H),
                       beta.reshape(2, H), linear("attn.sse_e_proj", x, 4))
    mem = rms(mem, weight("attn.sse_o_norm.weight", D))
    local = attention(history, pos,
                      linear("attn.swa_q_proj", x, N).reshape(H, D),
                      linear("attn.swa_k_proj", x, K * D).reshape(K, D),
                      linear("attn.swa_v_proj", x, K * D).reshape(K, D),
                      weight("attn.swa_q_norm.weight", D), weight("attn.swa_k_norm.weight", D))

    def project(kind, z):
        return rms(linear(f"attn.{kind}_o_proj", z, X), weight(f"attn.{kind}_merge_norm.weight", X))

    merged = (project("sse", mem) + project("swa", local)) / 2
    residual = hidden + merged
    y = rms(residual, weight("mlp_norm.weight", X))
    ff = silu(linear("mlp.gate_proj", y, F)) * linear("mlp.up_proj", y, F)
    return np.concatenate([local.ravel(), merged, residual + linear("mlp.down_proj", ff, X)])


def fixtures(mode):
    rng = np.random.default_rng(515)
    if mode == "window":
        data = rng.standard_normal((260, N + 2*K*D + 2*D)).astype(np.float32)
        data[:, -2*D:] = rng.uniform(.7, 1.3, 2*D)
        data[0, N+K*D:N+2*K*D] = 8.0  # distinctive value, evicted at position 128
        data[[127, 128, 255, 256], :N] = 0  # uniform averages across both wrap points
    else:
        data = rng.standard_normal((131 if mode == "extended" else 6, X)).astype(np.float32)
    data[-1] = data[0]
    history, expected = [], []
    state = np.zeros((5, H, D, D)) if mode != "window" else None
    for t, row in enumerate(data.astype(np.float64)):
        pos = t if t < len(data) - 1 else 0
        if pos == 0:
            history.clear()
            if state is not None:
                state.fill(0)
        if mode == "window":
            q, k, v, qn, kn = np.split(row, [N, N+K*D, N+2*K*D, N+2*K*D+D])
            expected.append(attention(history, pos, q.reshape(H, D), k.reshape(K, D),
                                      v.reshape(K, D), qn, kn).ravel())
        else:
            expected.append(block(row, state, history, pos))
    return data, np.stack(expected)


def check(exe, mode):
    inputs, want = fixtures(mode)
    for threads in ("1", "4"):
        raw = subprocess.run([exe, mode, threads], input=inputs.tobytes(),
                             stdout=subprocess.PIPE, check=True).stdout
        got = np.frombuffer(raw, dtype=np.float32).reshape(want.shape)
        errors = np.abs(got - want)
        print(f"{mode} threads={threads} steps={len(inputs)} max_abs={errors.max():.4g} "
              f"rmse={np.sqrt(np.mean(errors**2)):.4g}", flush=True)
        np.testing.assert_allclose(got[-1], got[0], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(got, want, atol=5e-5, rtol=5e-5)
        if mode == "window":
            for t in (127, 128, 255, 256):
                np.testing.assert_allclose(got[t], want[t], atol=2e-6, rtol=2e-6)


def check_trained(exe, shard):
    reader = runpy.run_path(str(Path(__file__).with_name("convert-think.py")))
    prefix = "model.layers.4."
    for name, shape, stream in reader["tensors"](shard):
        if name.startswith(prefix):
            bits = np.frombuffer(stream.read(), dtype="<u2").astype(np.uint32)
            trained[name[len(prefix):]] = (bits << 16).view(np.float32).reshape(shape)
    if len(trained) != 27:
        raise ValueError("Expected 27 tensors for hybrid layer 4 in shard 2")
    inputs, want = fixtures("block")
    with tempfile.TemporaryFile() as f:
        for name in sorted(trained):
            trained[name].tofile(f)
        inputs.tofile(f)
        f.seek(0)
        raw = subprocess.run([exe, "real", "4"], stdin=f, stdout=subprocess.PIPE, check=True).stdout
    got = np.frombuffer(raw, dtype=np.float32).reshape(want.shape)
    errors = np.abs(got - want)
    print(f"layer 4 BF16 weights expanded to FP32, max_abs={errors.max():.4g} "
          f"rmse={np.sqrt(np.mean(errors**2)):.4g}", flush=True)
    np.testing.assert_allclose(got, want, atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(got[-1], got[0], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    runner = str(Path(sys.argv[1]).resolve())
    check(runner, "window")
    check(runner, "extended" if "--extended" in sys.argv[2:] else "block")
    if "--shard" in sys.argv:
        check_trained(runner, Path(sys.argv[sys.argv.index("--shard") + 1]))
    print("PASS")
