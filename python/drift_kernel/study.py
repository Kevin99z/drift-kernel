"""Paired start/finish timing and native input diagnostics for reward studies."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from .config import load_config
from .env import DriftEnv, configuration_hash, OBSERVATION_SCHEMA_VERSION, REWARD_VERSION
from .replay import frame, save_replay
from .rewards import CORNER_DRIFT_PER_METRE, corner_line_score, minimum_sustain_angle, wall_clearance


METRICS=('corner_seconds','wall_near_seconds','held_after_protection_seconds','drag_drift_seconds',
         'small_angle_drag_seconds','initiation_events')


def aggregate_trials(rows, timeout):
    if not rows:
        raise ValueError('At least one evaluation episode required')
    success=[r for r in rows if r['is_success']]
    times=[r['segment_seconds'] for r in success]
    result={'episodes':len(rows),'successes':len(success),'completion_rate':len(success)/len(rows),
            'mean_capped_seconds':statistics.mean(r['segment_seconds'] if r['is_success'] else timeout for r in rows),
            'mean_success_seconds':statistics.mean(times) if times else None,
            'median_success_seconds':statistics.median(times) if times else None,
            'mean_finish_speed_kmh':statistics.mean(r['finish_speed_kmh'] for r in success) if success else None}
    for key in (*METRICS,'collisions','nitro_collected','nitro_used','small_boost_used','strict_target_weighted_metres'):
        result['mean_'+key]=statistics.mean(r.get(key,0.) for r in rows)
    line_weight=sum(r.get('line_distance',0.) for r in rows)
    result['line_rmse_metres']=math.sqrt(sum(r.get('line_squared_error',0.) for r in rows)/line_weight) if line_weight>0 else None
    return result


def measure_state(course, projection, previous, state, action, params, collider, dt):
    metrics=dict.fromkeys(METRICS,0.)
    line,offset,error=corner_line_score(course,projection)
    if offset is None:
        return metrics
    metrics['corner_seconds']=dt
    if state['grounded'] and wall_clearance(course,state,collider)<.3:
        metrics['wall_near_seconds']=dt
    protection=(.17000000178813934 if state['triggerType'] in (2,4) else params['triggerDuration'])+params['minDriftDuration']
    if previous['phase']=='grip' and state['phase']=='trigger':
        metrics['initiation_events']=1.
    if action[2] and state['phase']=='held' and state['driftTime']>protection:
        metrics['held_after_protection_seconds']=dt
    if (not action[2] and state['grounded'] and state['phase'] in ('slip','released')
            and state['forceSlip'] and state['driftTime']>protection):
        vx,vz=state['velocity']['x'],state['velocity']['z'];speed=math.hypot(vx,vz)
        sine,cosine=math.sin(state['heading']),math.cos(state['heading'])
        forward,side=vx*sine+vz*cosine,vx*cosine-vz*sine
        if speed>params['exitDriftSpeed'] and forward>0:
            metrics['drag_drift_seconds']=dt
            excess=abs(math.atan2(side,forward))-minimum_sustain_angle(params['exitAngle'])
            if 0<excess<math.radians(12):metrics['small_angle_drag_seconds']=dt
    return metrics


def choose_action(model, obs, deterministic=True, temperature=None):
    if temperature is None:
        return model.predict(obs,deterministic=deterministic)[0]
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Sampling temperature must be positive and finite')
    import torch
    model.policy.set_training_mode(False)
    with torch.no_grad():
        tensor,_=model.policy.obs_to_tensor(obs)
        distributions=model.policy.get_distribution(tensor).distribution
        return torch.stack([torch.distributions.Categorical(logits=d.logits/temperature).sample()
                            for d in distributions],dim=1).cpu().numpy()[0]


def evaluate_checkpoint(checkpoint, config, seeds, output, randomize=True, deterministic=True, temperature=None):
    from stable_baselines3 import PPO
    import torch
    seeds=tuple(seeds)
    from .train import implementation_hash
    checkpoint=Path(checkpoint);metadata=json.loads(checkpoint.with_suffix('.json').read_text())
    preset=metadata['reward_preset'];env=DriftEnv(config,stage='right_angle',decision_hz=60,reward_preset=preset)
    if (metadata['config_hash']!=configuration_hash({**config,'dt':1/60})
            or metadata['course_hash']!=env.course_hash or metadata['observation_names']!=list(env.observation_names)
            or metadata['implementation_hash']!=implementation_hash()
            or metadata['reward_version']!=REWARD_VERSION or metadata['observation_schema']!=OBSERVATION_SCHEMA_VERSION
            or metadata['physics_hz']!=60 or metadata['decision_hz']!=20):
        env.close();raise ValueError('Study checkpoint does not match the current timed-course implementation')
    model=PPO.load(checkpoint,device='cpu');rows=[];first_frames=[]
    try:
        for number,seed in enumerate(seeds):
            torch.manual_seed(seed+987654)
            obs,info=env.reset(seed=seed,options={'randomize':randomize,'corner_index':number%2})
            totals=defaultdict(float);frames=[frame(env.state,info)];done=False
            while not done:
                action=choose_action(model,obs,deterministic,temperature)
                for _ in range(3):
                    previous=env.state;water=env.ledger.high_water
                    obs,_,term,trunc,info=env.step(action)
                    measurements=measure_state(env.course,env.projection,previous,env.state,action,
                                               env.config['parameters'],env.config['collider'],env.dt)
                    for k,v in measurements.items():totals[k]+=v
                    _,offset,error=corner_line_score(env.course,env.projection)
                    moved=math.hypot(env.state['position']['x']-previous['position']['x'],env.state['position']['z']-previous['position']['z'])
                    distance=min(moved,max(0.,env.ledger.high_water-water))
                    if offset is not None:
                        totals['line_distance']+=distance;totals['line_squared_error']+=error*error*distance
                    done=term or trunc
                    if done:break
                if number==0:
                    recorded=frame(env.state,info,action.tolist());recorded['segment_seconds']=info['segment_seconds'];frames.append(recorded)
            rows.append({'seed':seed,**info,**totals,'nitro_collected':env.state['nitroCollected'],
                         'strict_target_weighted_metres':info['reward_totals']['corner_drift']/CORNER_DRIFT_PER_METRE})
            if number==0:first_frames=frames
        report={'preset':preset,'training_seed':metadata['seed'],'training_steps':metadata['model_timesteps'],
                'checkpoint_manifest':metadata,'deterministic_policy':deterministic and temperature is None,'sampling_temperature':temperature,'randomized_starts':randomize,'seeds':list(seeds),
                'ranking':'Minimize mean start-to-fixed-finish seconds; failures cost the 20s timeout, not their early exit time.',
                'aggregate':aggregate_trials(rows,env._stage_limit),'trials':rows}
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        (output/'report.json').write_text(json.dumps(report,indent=2))
        save_replay(output/'replay.html',env.course,first_frames,{'stage':'right_angle','evaluation':report['aggregate']},collider=env.config['collider'])
        return report
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--start-seed',type=int,default=21000)
    parser.add_argument('--episodes',type=int,default=40);parser.add_argument('--fixed-start',action='store_true')
    sampling=parser.add_mutually_exclusive_group()
    sampling.add_argument('--temperature',type=float)
    sampling.add_argument('--stochastic',action='store_true')
    sampling.add_argument('--compare-sampling',action='store_true')
    args=parser.parse_args()
    if args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature<=0):parser.error('Positive finite temperature required')
    if args.episodes<1:parser.error('Positive episode count required')
    for deterministic in ((True,False) if args.compare_sampling else (not args.stochastic,)):
        output=args.output/('deterministic' if deterministic else 'stochastic') if args.compare_sampling else args.output
        report=evaluate_checkpoint(args.checkpoint,load_config(args.config),range(args.start_seed,args.start_seed+args.episodes),output,not args.fixed_start,deterministic,args.temperature)
        print(json.dumps({'deterministic':report['deterministic_policy'],'temperature':args.temperature,**report['aggregate']},indent=2))


if __name__=='__main__':main()
