"""Estimate per-channel thresholds from the first prompt only."""
import sys
import numpy as np

x = np.memmap(sys.argv[1], mode="r", dtype="=f4", shape=(112,36,2,9728))
if not np.isfinite(x).all():
    raise ValueError("nonfinite capture")
profiles = np.zeros((2,36,9728), dtype="=f4")
print("level,layer,calibration_pct,skipped_pct,error_pct,empty_blocks_pct,suffix_pct")
for level, budget in enumerate((0.01, 0.025)):
    for i in range(36):
        gate, up = x[:16,i,0], x[:16,i,1]
        rms = np.sqrt(np.mean(up**2, axis=0))
        scale = np.maximum(rms, 0.5*rms.mean())
        if np.any(scale<=0):
            raise ValueError("empty calibration")
        mag = (np.abs(gate)*scale).ravel()
        energy = (gate*up).astype(np.float64).ravel()**2
        order = np.argsort(mag, kind="stable")
        cumulative = np.cumsum(energy[order])
        b = np.searchsorted(cumulative, cumulative[-1]*budget**2)
        cutoff = mag[order[b]]/scale
        calibration = np.abs(gate)<cutoff
        frac = calibration.mean()
        if level or frac>=0.2:
            profiles[level,i] = cutoff
        a, u = x[16:,i,0],x[16:,i,1]
        skip = np.abs(a)<cutoff
        power = (a*u).astype(np.float64)**2
        err = np.sqrt(power[skip].sum()/power.sum())
        block = skip.reshape(len(a),38,256).all(axis=2)
        suffix = np.logical_and.accumulate(block[:,::-1],axis=1)
        print(level+1,i+1,*(f"{v*100:.6f}" for v in
                            (frac,skip.mean(),err,block.mean(),suffix.mean())),sep=",")
profiles.tofile(sys.argv[2])
