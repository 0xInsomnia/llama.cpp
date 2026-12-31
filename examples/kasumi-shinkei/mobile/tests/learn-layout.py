"""Fit an FFN permutation on the first 16 steps. Report subsequent steps separately."""
import sys
import numpy as np

L, N = 36, 9728
wide = len(sys.argv)==5 and sys.argv[4]=="wide"
if not wide and len(sys.argv)!=4:
    raise SystemExit("usage: learn-layout.py gate.bin thresholds.bin layout.bin [wide]")
x = np.memmap(sys.argv[1], mode="r", dtype="=f4", shape=(112, L, 2, N))
thresholds = np.fromfile(sys.argv[2], dtype="=f4").reshape(2, L, N)[int(wide)]
if not np.isfinite(x).all() or not np.isfinite(thresholds).all():
    raise ValueError("nonfinite data")
indices = np.tile(np.arange(N, dtype="=i4"), (L, 1))
print("layer,selected,set,order,steps,omitted,empty256,tail256,ideal256")
for l, cutoff in enumerate(thresholds):
    if not cutoff.any():
        continue
    if not (cutoff > 0).all():
        raise ValueError("partial profile")
    ratio = np.abs(x[:, l, 0]) / cutoff
    mask = ratio < 1
    quiet = mask[:16]
    history = (1 << np.arange(16)) @ quiet
    order = np.lexsort((-ratio[:16].max(axis=0), history, quiet.sum(axis=0)))
    if not np.array_equal(np.sort(order), indices[l]):
        raise ValueError("permutation")
    def counts(m):
        empty = m.reshape(len(m), N//256, 256).all(axis=2)
        return empty.sum(), np.logical_and.accumulate(empty[:, ::-1], axis=1).sum()
    # Only pack when the fitted suffix covers at least 10% of the columns.
    select = counts(quiet[:, order])[1] * 10 >= 16 * (N//256)
    for name, part in (("fit", quiet), ("eval", mask[16:])):
        for kind, a in (("original", part), ("learned", part[:, order])):
            print(l+1, int(select), name, kind, len(a), a.sum(), *counts(a), (a.sum(axis=1)//256).sum(), sep=",")
    if select:
        indices[l] = order
indices.tofile(sys.argv[3])
