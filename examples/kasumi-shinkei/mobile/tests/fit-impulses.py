"""Fit layer and channel pulse rules on Q4, score isolated products on new text."""
from pathlib import Path
import sys
import numpy as np

L, D, T = 36, 9728, 16
path, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
if path.stat().st_size != 10*T*L*2*D*4:
    raise ValueError("incomplete trace")
data = np.memmap(path, mode="r", dtype="=f4", shape=(10*T,L,2,D))
original = np.fromstring(Path(__file__).resolve().parents[2].joinpath(
    "gate-cutoffs.inc").read_text().replace("f","").strip().rstrip(","), sep=",", dtype=np.float32)
assert original.shape == (L,)
rates = (17,30,50,70)
modes = ["G","H"] + [f"{p}{r}" for p in ("S","P","B4_","B16_","B256_") for r in rates]
err = {m:np.zeros((6*T,L),dtype=float) for m in modes}
omitted = {m:0 for m in modes}
profiles = {m:np.zeros((L,2,D), dtype="=f4") for m in modes if not m.startswith("B")}
base = np.zeros_like(err["G"])

def norm2(a):
    return np.einsum("ij,ij->i", a, a, dtype=np.float64)

for i in range(L):
    g, u = data[:,i,0], data[:,i,1]
    if not np.isfinite(g).all() or not np.isfinite(u).all():
        raise ValueError("nonfinite reference")
    x, y = np.abs(g[:4*T]), u[:4*T]
    a, b = np.abs(g[4*T:]), u[4*T:]
    base[:,i] = norm2(a*b)
    def score(name, mask, value=0):
        err[name][:,i] = norm2(a*(b-value)*mask)
        omitted[name] += mask.sum()
    def save(name, cutoff, value=0):
        profiles[name][i,0] = cutoff
        profiles[name][i,1] = value
        score(name, a<profiles[name][i,0], profiles[name][i,1])
    save("G", original[i])
    # Ridge shrinkage toward zero and a small shared variance floor.
    # A missing dot is approximated by a static channel mean.
    mu = y.mean(axis=0)*np.float32(.875)
    residual = y-mu
    variance = (residual**2).mean(axis=0)
    sigma = np.sqrt(variance + np.float32(.0625)*variance.mean())
    if not (sigma>0).all():
        raise ValueError("invalid calibration")
    rank = x*sigma
    idx = np.argsort(rank.ravel())
    cost = np.cumsum(((x*residual).ravel()[idx]).astype(np.float64)**2)
    budget = norm2(x*y).sum()*.045**2
    j = np.searchsorted(cost,budget)
    save("H", rank.ravel()[idx[min(j,len(idx)-1)]]/sigma, mu)
    for r in rates:
        save(f"S{r}", np.float32(np.quantile(x,r/100)))
        save(f"P{r}", np.float32(np.quantile(rank,r/100))/sigma, mu)
    for k in (4,16,256):
        def grouped(v):
            return np.sum(v.reshape(len(v),-1,k)**2,axis=2)
        train, test = grouped(x), grouped(a)
        for r in rates:
            score(f"B{k}_{r}", np.repeat(test<np.quantile(train,r/100),k,axis=1))

print("profile,skipped_pct,relative_l2_pct,mean_layer_l2_pct")
if not (base>0).all():
    raise ValueError("zero norm")
for m in modes:
    if m in profiles:
        profiles[m].tofile(out/(m+".bin"))
    ratio = np.sqrt(err[m].sum(axis=1)/base.sum(axis=1))
    print(f"{m},{100*omitted[m]/(6*T*L*D):.5f},{100*ratio.mean():.5f},"
          f"{100*np.sqrt(err[m]/base).mean():.5f}")
