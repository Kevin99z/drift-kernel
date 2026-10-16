"""Audit frozen durations from reached states on a flat, unbounded native surface.

Preserves actual drift/boost history. Only the world-specific ground query cache
is dropped. This isolates the .5s terminal-speed objective; it does not assess
wall clearance or alter/retune the frozen actor.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics

from .config import load_config
from .countersteer import require_orbit, slip_angle
from .env import configuration_hash
from .frozen_countersteer import FrozenCountersteer
from .native import Simulation


def rollout(config,state,turn,ticks):
    if turn not in (-1,1) or not 1<=ticks<=90 or state['boostRemaining']<(ticks+31)/60:
        raise ValueError('Actual nitro clock must cover hold and .5s release')
    sim=Simulation({**config,'dt':1/60})
    initial=copy.deepcopy(state);initial.pop('groundContact',None);sim.restore(initial)
    returning=0
    for tick in range(ticks+30):
        held=tick<ticks
        result=sim.step({'throttle':True,'brake':False,'steer':-turn if held else 0,
                         'drift':held,'boost':False,'smallBoost':False})
        returning+=int(held and result['telemetry']['driftReturning'])
    final=result['state']
    return {'speed_kmh':3.6*math.hypot(final['velocity']['x'],final['velocity']['z']),
            'slip_degrees':math.degrees(slip_angle(final)),'native_return_ticks':returning,
            'nitro_remaining':final['boostRemaining']}


def audit_entries(config,skill,entries,limit=64):
    require_orbit(config);rows=[]
    for entry in entries[:limit]:
        state=entry['state'];turn=entry['turn'];chosen=skill.ticks(state,turn,config['parameters'])
        if chosen!=entry['hold_ticks']:raise ValueError('Recorded duration differs from frozen actor')
        maximum=min(90,math.floor(state['boostRemaining']*60-31+1e-8))
        outcomes=[(ticks,rollout(config,state,turn,ticks)) for ticks in range(1,maximum+1)]
        if not outcomes or chosen>maximum:raise ValueError('Invalid reachable invocation clock')
        best_ticks,best=max(outcomes,key=lambda item:item[1]['speed_kmh'])
        result=outcomes[chosen-1][1]
        rows.append({'seed':entry['seed'],'hold_ticks':chosen,'oracle_ticks':best_ticks,
                     'initial_slip_degrees':math.degrees(slip_angle(state)),
                     'initial_nitro_remaining':state['boostRemaining'],**result,
                     'oracle_speed_kmh':best['speed_kmh'],'speed_regret_kmh':best['speed_kmh']-result['speed_kmh']})
    return {'samples':len(rows),'skill_fingerprint':skill.fingerprint,
            'objective':'Native speed .5s after releasing both keys; actual nitro clock, no refill.',
            'surface':'Flat unbounded native surface; world ground cache dropped; vehicle history preserved.',
            'mean_speed_regret_kmh':statistics.mean(r['speed_regret_kmh'] for r in rows) if rows else None,
            'max_speed_regret_kmh':max((r['speed_regret_kmh'] for r in rows),default=None),'trials':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','skill','report','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=64);args=p.parse_args()
    if not 1<=args.limit<=10000:p.error('Limit must be 1..10000')
    config=load_config(args.config);skill=FrozenCountersteer.load(args.skill,config)
    source=json.loads(args.report.read_text());manifest=source['checkpoint_manifest']
    if manifest['skill_fingerprint']!=skill.fingerprint or manifest['config_hash']!=configuration_hash({**config,'dt':1/60}):
        raise ValueError('Report configuration/skill mismatch')
    result=audit_entries(config,skill,source['reachable_starts'],args.limit)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='trials'},indent=2))


if __name__=='__main__':main()
