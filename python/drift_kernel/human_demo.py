"""Read recorded controls for direct-input CPU and CUDA comparisons."""
import hashlib
import json
from pathlib import Path


def load_replay(path):
    """Per-tick [steer+1, brake, drift, nitrogen, small_boost] from a recorded replay, plus its digest."""
    data=Path(path).read_bytes();actor=json.loads(data)['actors'][0]
    events={e['tick']:e['input'] for e in actor['inputs']};current=None;ticks=[]
    for tick in range(actor['durationTicks']+2):
        current=events.get(tick,current)
        ticks.append(None if current is None else [current['steer']+1,int(current['brake']),int(current['drift']),
                                                   int(current['boost']),int(current['smallBoost'])])
    return ticks,hashlib.sha256(data).hexdigest()
