"""Emit one threshold per layer from the counting prompt of capture-gate.cpp."""
import sys
import numpy as np

capture=np.memmap(sys.argv[1],mode='r',dtype='=f4',shape=(112,36,2,9728))
for i in range(36):
    gate,up=capture[:16,i,0],capture[:16,i,1]
    magnitude=np.abs(gate.ravel())
    energy=(gate*up).astype(np.float64).ravel()**2
    order=np.argsort(magnitude,kind='stable')
    cumulative=np.cumsum(energy[order])
    if not np.isfinite(cumulative[-1]) or cumulative[-1]<=0:
        raise ValueError('bad calibration')
    index=np.searchsorted(cumulative,cumulative[-1]*0.045**2)
    print(f'{magnitude[order[index]]:.9g}f,',end='\n' if i%4==3 else ' ')
