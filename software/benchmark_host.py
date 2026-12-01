"""Measure host delta arithmetic separately from simulated accelerator cycles."""
import json,time,platform
from pathlib import Path
import numpy as np
xs=[np.loadtxt('data/video/X%d.txt'%i,dtype=np.int16).reshape(8,16,16) for i in range(4)]
times=[]
for _ in range(15):
    start=time.perf_counter_ns()
    for _ in range(1000):
        delta=[np.clip(x-xs[0],-8,7).astype(np.int8) for x in xs[1:]]
    times.append((time.perf_counter_ns()-start)/1000/1000)
result={'host':platform.node(),'python':platform.python_version(),'numpy':np.__version__,
    'subtractions':6144,'clipped_elements':6144,'packed_delta_bytes':3072,
    'reference_input_bytes':2048,'stored_Y0_bytes':256*8*24//8,
    'host_compute_median_us':float(np.median(times)),
    'measurement':'15 batches of 1000 repetitions on cached arrays; excludes I/O, packing and transfers; NumPy int16 subtraction, clipping, int8 conversion'}
Path('results/host_delta.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
