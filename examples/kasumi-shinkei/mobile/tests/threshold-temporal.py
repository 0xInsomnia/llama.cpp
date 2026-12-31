"""Exploratory error vs omitted groups. No weight, latency or language-quality estimate."""
import csv
import sys
import numpy as np


def blocks(x):
    return x.reshape(6, 32, 4, 76, 32, 4)


x = np.fromfile(sys.argv[1], dtype=np.float32).reshape(16+6*32, 4, 76, 128)
if not np.isfinite(x).all():
    raise ValueError("nonfinite capture")
peak = np.max(np.abs(x), axis=-1, keepdims=True)
scale = np.where(peak == 0, np.float32(1), peak / np.float32(127))
# Round away from zero at half-integers as in spike-lab.h.
a = x / scale
q = (np.sign(a) * np.floor(np.abs(a).astype(np.float64)+0.5)).clip(-127, 127).astype(np.int16)
bits = np.zeros_like(q[0], dtype=np.int32)
for v in q[:16]:
    bits = 2*bits + (v != 0)
counts = np.sum((bits[..., None] >> np.arange(16)) & 1, axis=-1)
order = np.argsort(counts*65536 + bits, axis=-1, kind="stable")
values = blocks(np.take_along_axis(q[16:], order[None], axis=-1))
cur = values[:, 1:]
scales = scale[16:].reshape(6, 32, 4, 76, 1, 1)[:, 1:].astype(np.float64)
axes = (0, 1, 3, 4, 5)
energy = np.sum((cur*scales)**2, axis=axes)
with open(sys.argv[2], newline="") as file:
    totals = {(int(r["sample"]), int(r["layer"])): r for r in csv.DictReader(file)}
layers = (3, 4, 18, 36)
print("layer,threshold,method,omitted_pct,input_relative_l2_pct")
for threshold in (0, 1, 2, 4, 8, 16):
    for method in ("magnitude", "hold"):
        if method == "magnitude":
            skip = np.max(np.abs(cur), axis=-1, keepdims=True) <= threshold
            reconstructed = np.where(skip, 0, cur)
        else:
            skip = np.empty(cur.shape[:-1]+(1,), dtype=bool)
            reconstructed = np.empty_like(cur)
            held = values[:, 0]
            for t in range(31):
                skip[:, t] = np.max(np.abs(cur[:, t]-held), axis=-1, keepdims=True) <= threshold
                held = np.where(skip[:, t], held, cur[:, t])
                reconstructed[:, t] = held
        signal_error = np.sum(((cur-reconstructed)*scales)**2, axis=axes)
        for i, layer in enumerate(layers):
            mask = skip[:, :, i]
            if not threshold:
                field = "qzero" if method == "magnitude" else "qsame"
                for sample in range(6):
                    if mask[sample].sum() != int(totals[sample+1, layer][field]):
                        raise ValueError("zero threshold mismatch")
            error = np.sqrt(signal_error[i]/energy[i])
            print(f"{layer},{threshold},{method},{100*mask.mean():.4f},{100*error:.4f}")
