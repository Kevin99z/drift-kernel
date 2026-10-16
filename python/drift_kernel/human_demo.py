"""Demonstrations from the user's recorded inputs, for a behaviour-cloning warm start.

The replay holds one input per native tick. Each 20Hz decision takes the input of the first native tick it covers
(sample and hold) and is executed through FrozenCornerEnv, so walls, the frozen countersteer duration, its
eligibility checks and the native physics are exactly those the actor faces; a human opposite+I request is
handed to the frozen skill or rejected like any actor request. Only training entries are used, and the replay
window of every rollout must end before the first validation entry's source tick. The label is the user's
request at that decision; decisions that start while the frozen skill owns the controls are not labelled,
since the actor's output is ignored there. There is no expert for states the user never visited, so no DAgger.
"""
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


def collect(env,track,ticks,perturbations,seed,gamma,data):
    """One fixed and `perturbations` randomized (training reset jitter) rollouts per training entry.

    Successful rollouts add (observation, user action, discounted return) samples to `data`.
    """
    train=track.indices('train');validation=track.indices('validation')
    limit=min((track.entries[i]['source_tick'] for i in validation),default=len(ticks))
    episodes=[]
    for order,index in enumerate(train):
        for k in range(perturbations+1):
            episode_seed=seed+order*(perturbations+1)+k
            obs,_=env.reset(seed=episode_seed,options={'randomize':k>0,'entry_index':index})
            tick=track.entries[index]['source_tick'];done=False;rows=[]
            while not done:
                if tick+3>=min(limit,len(ticks)) or ticks[tick+1] is None:
                    raise ValueError('Human replay window reaches validation laps or the end of the recording')
                action=ticks[tick+1];owned=env.controller.active
                obs_next,reward,term,trunc,info=env.step(action);done=term or trunc
                rows.append((obs,action,reward,owned));obs=obs_next;tick+=3
            value=0.;returns=[]
            for row in reversed(rows):value=row[2]+gamma*value;returns.append(value)
            returns.reverse();labelled=0
            if info['is_success']:
                for (x,y,_,owned),g in zip(rows,returns):
                    if owned:continue
                    data['x'].append(x);data['y'].append(y);data['returns'].append(g);labelled+=1
            episodes.append({'entry_index':index,'seed':episode_seed,'perturbed':k>0,'is_success':info['is_success'],
                             'equivalent_seconds':info['equivalent_seconds'],'segment_seconds':info['segment_seconds'],
                             'collisions':info['collisions'],'countersteer_calls':info['countersteer_calls'],
                             'countersteer_rejected':info['countersteer_rejected'],'decisions':len(rows),
                             'skill_owned':sum(row[3] for row in rows),'labelled':labelled})
    return episodes
