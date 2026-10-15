"""Train a deterministic, standalone Orbit countersteer-duration policy."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from .config import load_config
from .countersteer import CountersteerEnv, DURATIONS, OBSERVATION_NAMES, require_orbit, duration_observation
from .env import configuration_hash
from .train import implementation_hash


def skill_hash():
    digest=hashlib.sha256(implementation_hash().encode())
    for name in ('countersteer.py','train_countersteer.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def load_duration_policy(checkpoint,config):
    require_orbit(config);checkpoint=Path(checkpoint)
    metadata=json.loads(checkpoint.with_suffix('.json').read_text())
    if (metadata['skill_hash']!=skill_hash()
            or metadata['config_hash']!=configuration_hash({**config,'dt':1/60})
            or metadata['observation_names']!=list(OBSERVATION_NAMES)
            or metadata['durations_seconds']!=list(DURATIONS)):
        raise ValueError('Duration checkpoint does not match current source, schema or Orbit configuration')
    model=PPO.load(checkpoint,device='cpu')
    if model.action_space.n!=len(DURATIONS) or model.observation_space.shape!=(len(OBSERVATION_NAMES),):
        raise ValueError('Invalid duration policy spaces')
    return model


def predict_duration(model,state,turn,params):
    """Deterministic one-shot selection; caller executes opposite+I then releases both."""
    if turn not in (-1,1):raise ValueError('Original drift direction must be -1 or 1')
    action=int(model.predict(duration_observation(state,turn,params),deterministic=True)[0])
    return DURATIONS[action]


def warm_start(model,config,cases,seed):
    """Enumerate native durations offline, then teach the actor maximum speed."""
    env=CountersteerEnv(config);observations=[];labels=[]
    try:
        for number in range(cases):
            obs,info=env.reset(seed=seed+number);valid=[]
            for action in range(len(DURATIONS)):
                env.reset(seed=seed+number,options=info['initial_conditions'])
                _,reward,_,_,result=env.step(action)
                if result['is_success']:valid.append((reward,action))
            if valid:observations.append(obs);labels.append(max(valid)[1])
    finally:env.close()
    if not observations:raise ValueError('No feasible teacher examples')
    x=torch.as_tensor(np.asarray(observations),device=model.device)
    y=torch.as_tensor(labels,dtype=torch.long,device=model.device)
    optimizer=torch.optim.Adam(model.policy.parameters(),lr=1e-3)
    model.policy.set_training_mode(True)
    for _ in range(2000):
        indices=torch.randint(len(x),(min(128,len(x)),),device=model.device)
        logits=model.policy.get_distribution(x[indices]).distribution.logits
        loss=torch.nn.functional.cross_entropy(logits,y[indices])
        optimizer.zero_grad();loss.backward();optimizer.step()
    model.policy.set_training_mode(False)
    return {'sampled_states':cases,'labeled_states':len(labels),'gradient_steps':2000,
            'seed_start':seed,'objective':f'Maximum terminal speed over all {len(DURATIONS)} native duration rollouts'}


def evaluate(model,config,seeds,with_oracle=True,record_path=None,fixed_action=None):
    env=CountersteerEnv(config,record=record_path is not None);rows=[]
    try:
        for number,seed in enumerate(seeds):
            obs,_=env.reset(seed=seed)
            action=int(model.predict(obs,deterministic=True)[0]) if fixed_action is None else fixed_action
            _,reward,_,_,info=env.step(action)
            chosen={'seed':seed,'action':action,'reward':reward,**info}
            if number==0 and record_path is not None:
                Path(record_path).write_text(json.dumps({'result':chosen,'frames':env.frames},indent=2))
            if with_oracle:
                options=info['initial_conditions'];valid=[];outcomes={}
                for candidate in range(len(DURATIONS)):
                    env.reset(seed=seed,options=options)
                    _,_,_,_,out=env.step(candidate)
                    outcomes[candidate]=out
                    if out['is_success']:valid.append((out['finish_speed_kmh'],candidate))
                oracle=max(valid) if valid else None
                chosen.update(oracle_feasible=bool(oracle),oracle_speed_kmh=oracle[0] if oracle else None,
                    oracle_action=oracle[1] if oracle else None,
                    oracle_final_slip_degrees=outcomes[oracle[1]]['final_slip_degrees'] if oracle else None,
                    oracle_final_yaw_degrees=outcomes[oracle[1]]['final_yaw_degrees'] if oracle else None,
                    oracle_is_aligned=outcomes[oracle[1]]['is_aligned'] if oracle else None,
                    speed_regret_kmh=oracle[0]-info['finish_speed_kmh'] if oracle and info['is_success'] else None)
            rows.append(chosen)
    finally:env.close()
    successes=[r for r in rows if r['is_success']]
    regrets=[r['speed_regret_kmh'] for r in rows if r.get('speed_regret_kmh') is not None]
    return {'episodes':len(rows),'successes':len(successes),
        'mean_finish_speed_kmh':statistics.mean(r['finish_speed_kmh'] for r in rows),
        'aligned_episodes':sum(r['is_aligned'] for r in rows),
        'mean_absolute_slip_degrees':statistics.mean(abs(r['final_slip_degrees']) for r in rows),
        'median_absolute_slip_degrees':statistics.median(abs(r['final_slip_degrees']) for r in rows),
        'max_absolute_slip_degrees':max(abs(r['final_slip_degrees']) for r in rows),
        'mean_absolute_yaw_degrees':statistics.mean(abs(r['final_yaw_degrees']) for r in rows),
        'mean_reward':statistics.mean(r['reward'] for r in rows),
        'oracle_feasible':sum(r.get('oracle_feasible',False) for r in rows) if with_oracle else None,
        'mean_speed_regret_kmh':statistics.mean(regrets) if regrets else None,
        'mean_oracle_absolute_slip_degrees':statistics.mean(abs(r['oracle_final_slip_degrees']) for r in rows if r.get('oracle_feasible')) if with_oracle else None,
        'oracle_aligned_episodes':sum(bool(r.get('oracle_is_aligned')) for r in rows) if with_oracle else None,'trials':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=16384)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--episodes',type=int,default=64)
    parser.add_argument('--test-seed',type=int,default=31000)
    parser.add_argument('--teacher-cases',type=int,default=512)
    args=parser.parse_args()
    if args.steps<1 or args.episodes<1 or args.teacher_cases<0:parser.error('Positive training/evaluation counts and nonnegative teacher count required')
    config=load_config(args.config);require_orbit(config);torch.set_num_threads(2)
    probe=CountersteerEnv(config);check_env(probe);probe.close()
    args.output.mkdir(parents=True,exist_ok=True)
    vec=DummyVecEnv([lambda:CountersteerEnv(config) for _ in range(4)])
    vec.seed(args.seed)
    model=PPO('MlpPolicy',vec,device='cpu',seed=args.seed,n_steps=128,batch_size=128,n_epochs=4,
              gamma=1.,learning_rate=3e-4,ent_coef=.01,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]}},verbose=1)
    started=time.perf_counter()
    teacher=warm_start(model,config,args.teacher_cases,args.seed+5000) if args.teacher_cases else None
    if teacher:model.save(args.output/'duration-teacher.zip')
    model.learn(args.steps);elapsed=time.perf_counter()-started
    model.save(args.output/'duration.zip');vec.close()
    manifest={'task':'orbit_countersteer_duration_v3','seed':args.seed,'training_episodes':model.num_timesteps,
        'training_wall_seconds':elapsed,'teacher':teacher,'config_hash':configuration_hash({**config,'dt':1/60}),
        'skill_hash':skill_hash(),'observation_names':OBSERVATION_NAMES,'durations_seconds':DURATIONS,
        'physics_hz':60,'post_release_seconds':.5,'objective':'Maximum speed after .5s neutral straight under continuous nitro. Angle/yaw/native return are diagnostics only.',
        'initial_states':'Controlled mature-drift warm starts, not sampled driving trajectories.',
        'train_angle_degrees':[8,55],'train_relative_yaw_degrees':[-90,90],'train_speed_metres_per_second':[45,80]}
    (args.output/'duration.json').write_text(json.dumps(manifest,indent=2))
    # Select ONE fixed-duration baseline on validation, before any test outcome.
    validation_seeds=range(30000,30016)
    baseline=[]
    for action in range(len(DURATIONS)):
        report=evaluate(model,config,validation_seeds,False,fixed_action=action)
        baseline.append({'action':action,'hold_seconds':DURATIONS[action],
                         'successes':report['successes'],'mean_reward':report['mean_reward']})
    selected=max(baseline,key=lambda r:(r['successes'],r['mean_reward']))
    policy_validation={'ppo':evaluate(model,config,validation_seeds,False)}
    selected_policy='ppo'
    if teacher:
        distilled=PPO.load(args.output/'duration-teacher.zip',device='cpu')
        policy_validation['teacher']=evaluate(distilled,config,validation_seeds,False)
        if policy_validation['teacher']['mean_reward']>policy_validation['ppo']['mean_reward']:
            selected_policy='teacher';model=distilled;model.save(args.output/'duration.zip')
    manifest['selected_policy']=selected_policy
    (args.output/'duration.json').write_text(json.dumps(manifest,indent=2))
    selection={'validation_seeds':list(validation_seeds),'fixed_baseline':selected,
               'baseline_candidates':baseline,'selected_policy':selected_policy,
               'policy_validation':{k:{key:value for key,value in v.items() if key!='trials'} for k,v in policy_validation.items()},
               'test_seeds':list(range(args.test_seed,args.test_seed+args.episodes))}
    (args.output/'selection.json').write_text(json.dumps(selection,indent=2))
    test_seeds=selection['test_seeds']
    learned=evaluate(model,config,test_seeds,True,args.output/'replay.json')
    fixed=evaluate(model,config,test_seeds,False,fixed_action=selected['action'])
    report={'manifest':manifest,'selection':selection,'learned':learned,'fixed_duration':fixed}
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:{key:value for key,value in v.items() if key!='trials'} for k,v in (('learned',learned),('fixed_duration',fixed))},indent=2))


if __name__=='__main__':main()
