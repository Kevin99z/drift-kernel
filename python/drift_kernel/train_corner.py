"""Train whole-corner PPO while keeping the duration actor immutable."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .config import load_config
from .corner_env import FrozenCornerEnv
from .env import ACTION_SCHEMA, configuration_hash
from .frozen_countersteer import FrozenCountersteer
from .replay import save_replay
from .study import aggregate_trials, choose_action
from .train import implementation_hash
from .rewards import REWARD_PRESETS


def corner_hash():
    h=hashlib.sha256(implementation_hash().encode())
    for name in ('corner_env.py','frozen_countersteer.py','train_corner.py'):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def evaluate(model,config,skill,seeds,temperature=None,record=False,reward_preset='gather'):
    env=FrozenCornerEnv(config,skill,require_exit=True,record=record,diagnostics=True,reward_preset=reward_preset);rows=[];frames=[];starts=[]
    try:
        # Validation must not change the training actor's random stream.
        with torch.random.fork_rng(devices=[]):
            for i,seed in enumerate(seeds):
                torch.manual_seed(int(seed)+987654)
                obs,_=env.reset(seed=int(seed),options={'randomize':True,'corner_index':i%2})
                done=False
                while not done:
                    action=choose_action(model,obs,True,temperature)
                    obs,_,term,trunc,info=env.step(action);done=term or trunc
                rows.append({'seed':int(seed),**info})
                starts.extend({'seed':int(seed),**entry} for entry in env.controller.starts)
                if i==0:frames=env.frames.copy()
        return {'aggregate':aggregate_trials(rows,20.),'trials':rows,'temperature':temperature,
                'reachable_starts':starts},frames,env.course
    finally:env.close()


def checkpoint_metadata(config,skill,observations,seed,temperature=None,reward_preset='gather'):
    return {'schema':1,'task':'right_angle_frozen_countersteer_v1','config_hash':configuration_hash({**config,'dt':1/60}),
            'implementation_hash':corner_hash(),'skill_fingerprint':skill.fingerprint,
            'observation_names':list(observations),'action_schema':list(ACTION_SCHEMA),
            'physics_hz':60,'decision_hz':20,'require_countersteer_exit':True,'seed':seed,
            'selected_temperature':temperature,'reward_preset':reward_preset,
            'selection_objective':'Mean start-to-fixed-finish seconds; failures cost20s.'}


def load_corner_policy(path,config,skill):
    path=Path(path);metadata=json.loads(path.with_suffix('.json').read_text())
    probe=FrozenCornerEnv(config,skill,reward_preset=metadata['reward_preset'])
    try:
        if (metadata['task']!='right_angle_frozen_countersteer_v1' or metadata['implementation_hash']!=corner_hash()
                or metadata['config_hash']!=configuration_hash({**config,'dt':1/60})
                or metadata['skill_fingerprint']!=skill.fingerprint
                or metadata['observation_names']!=list(probe.observation_names)
                or metadata['action_schema']!=list(ACTION_SCHEMA) or metadata['physics_hz']!=60 or metadata['decision_hz']!=20):
            raise ValueError('Corner checkpoint physics, policy or schema mismatch')
        model=PPO.load(path,device='cpu')
        if model.observation_space.shape!=probe.observation_space.shape or not np.array_equal(model.action_space.nvec,probe.action_space.nvec):
            raise ValueError('Invalid corner policy spaces')
        return model,metadata
    finally:probe.close()


class CornerCallback(BaseCallback):
    def __init__(self,config,skill,output,seed,period,validation_seed,episodes,observations,reward_preset='gather'):
        super().__init__();self.config=config;self.skill=skill;self.output=output;self.seed=seed
        self.period=period;self.next_check=period;self.validation_seed=validation_seed;self.count=episodes
        self.observations=observations;self.best=float('inf');self.history=[];self.completed=[]
        self.reward_preset=reward_preset;self.implementation=corner_hash()
        incumbent=output/'best.json'
        if incumbent.exists():
            saved=json.loads(incumbent.read_text())
            if (saved['implementation_hash']!=self.implementation or saved['skill_fingerprint']!=skill.fingerprint
                    or saved['config_hash']!=configuration_hash({**config,'dt':1/60})
                    or saved['reward_preset']!=reward_preset or saved['validation_seed']!=validation_seed
                    or saved['validation']['episodes']!=episodes or not (output/'best.zip').exists()):
                raise ValueError('Existing incumbent uses different validation/configuration; use a new output directory')
            self.best=saved['validation']['mean_capped_seconds']
            history=output/'validation-history.json'
            if history.exists():self.history=json.loads(history.read_text())

    def _on_step(self):
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if done:self.completed.append({k:info.get(k) for k in ('is_success','reason','segment_seconds','elapsed_seconds',
                'require_countersteer_exit','countersteer_calls','countersteer_qualified_exits','nitro_used','small_boost_used')})
        if self.num_timesteps>=self.next_check:
            self.validate();self.next_check=self.num_timesteps+self.period
        return True

    def validate(self):
        if corner_hash()!=self.implementation:raise RuntimeError('Training source changed during this run')
        for temperature in (None,.5):
            report,_,_=evaluate(self.model,self.config,self.skill,range(self.validation_seed,self.validation_seed+self.count),temperature,reward_preset=self.reward_preset)
            a=report['aggregate'];score=a['mean_capped_seconds']
            row={'steps':self.num_timesteps,'temperature':temperature,**a};self.history.append(row)
            print('CORNER_VALIDATION '+json.dumps(row),flush=True)
            if score<self.best:
                self.best=score;path=self.output/'best.zip';self.model.save(path)
                metadata=checkpoint_metadata(self.config,self.skill,self.observations,self.seed,temperature,self.reward_preset)
                metadata['model_timesteps']=self.model.num_timesteps;metadata['validation']=row;metadata['validation_seed']=self.validation_seed
                path.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
                (self.output/'best-validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (self.output/'validation-history.json').write_text(json.dumps(self.history,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--skill',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=131072)
    p.add_argument('--warmup-steps',type=int,default=32768);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--checkpoint-period',type=int,default=32768);p.add_argument('--validation-seed',type=int,default=41000)
    p.add_argument('--validation-episodes',type=int,default=16);p.add_argument('--envs',type=int,default=4)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--resume',type=Path);p.add_argument('--eval-only',action='store_true')
    p.add_argument('--reward-preset',choices=REWARD_PRESETS,default='gather')
    p.add_argument('--evaluation-seed',type=int,default=42000);p.add_argument('--episodes',type=int,default=64)
    args=p.parse_args()
    if min(args.steps,args.checkpoint_period,args.validation_episodes,args.envs,args.threads,args.episodes)<=0 or args.warmup_steps<0 or args.envs>32:
        p.error('Positive bounded training/evaluation counts required')
    if args.eval_only and not args.resume:p.error('--eval-only requires --resume')
    torch.set_num_threads(args.threads);config=load_config(args.config);skill=FrozenCountersteer.load(args.skill,config)
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.eval_only and not args.resume and any(args.output.glob('*.zip')):p.error('Training output already has checkpoints; resume explicitly or use a new directory')
    if args.eval_only:
        model,metadata=load_corner_policy(args.resume,config,skill)
        report,frames,course=evaluate(model,config,skill,range(args.evaluation_seed,args.evaluation_seed+args.episodes),metadata['selected_temperature'],True,metadata['reward_preset'])
        report['checkpoint_manifest']=metadata;(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        save_replay(args.output/'replay.html',course,frames,{'stage':'right_angle','evaluation':report['aggregate']},collider=config['collider'])
        print(json.dumps(report['aggregate'],indent=2));return
    probe=FrozenCornerEnv(config,skill,reward_preset=args.reward_preset);check_env(probe,warn=True);observations=probe.observation_names;probe.close()
    vec=DummyVecEnv([lambda:Monitor(FrozenCornerEnv(config,skill,require_exit=False,reward_preset=args.reward_preset)) for _ in range(args.envs)]);vec.seed(args.seed)
    model=load_corner_policy(args.resume,config,skill)[0] if args.resume else PPO('MlpPolicy',vec,device='cpu',seed=args.seed,
        n_steps=128,batch_size=128,n_epochs=4,gamma=.995,learning_rate=3e-4,ent_coef=.01,
        policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]}},verbose=1)
    if args.resume:
        if json.loads(args.resume.with_suffix('.json').read_text())['reward_preset']!=args.reward_preset:p.error('Resume reward preset differs')
        model.set_env(vec)
    started=time.perf_counter()
    callback=CornerCallback(config,skill,args.output,args.seed,args.checkpoint_period,args.validation_seed,args.validation_episodes,observations,args.reward_preset)
    if args.resume:
        callback.init_callback(model);callback.validate() # Retain the loaded policy before any optimizer update.
    if args.warmup_steps and not args.resume:model.learn(args.warmup_steps)
    vec.env_method('set_required_exit',True)
    # Start the constrained phase at episode boundaries, preserving native legal starts.
    model._last_obs=vec.reset();model._last_episode_starts=np.ones(args.envs,dtype=bool)
    callback.next_check=model.num_timesteps+args.checkpoint_period
    model.learn(args.steps,callback=callback,reset_num_timesteps=False)
    callback.validate();model.save(args.output/'final.zip')
    metadata=checkpoint_metadata(config,skill,observations,args.seed,reward_preset=args.reward_preset);metadata['model_timesteps']=model.num_timesteps
    (args.output/'final.json').write_text(json.dumps(metadata,indent=2)+'\n')
    summary={'wall_seconds':time.perf_counter()-started,'seed':args.seed,'warmup_steps':0 if args.resume else args.warmup_steps,
             'constrained_steps':args.steps,'best_validation_seconds':callback.best,'validation_history':callback.history,
             'training_episodes':callback.completed,'skill_fingerprint_before':skill.fingerprint,
             'skill_fingerprint_after':FrozenCountersteer.load(args.skill,config).fingerprint}
    (args.output/'training.json').write_text(json.dumps(summary,indent=2)+'\n');vec.close()
    print('CORNER_TRAINING '+json.dumps({k:v for k,v in summary.items() if k not in ('training_episodes','validation_history')}),flush=True)


if __name__=='__main__':main()
