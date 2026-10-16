"""Train whole-corner PPO while keeping the duration actor immutable."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .config import load_config
from .corner_env import OBJECTIVES, SHAPING_REWARD_KEYS, TRANSITION_STAGES, FrozenCornerEnv, race_aggregate, validate_shaping_weight
from .corner_teacher import CornerTeacher, TeacherParams, run_episode
from .countersteer import slip_angle
from .env import ACTION_SCHEMA, configuration_hash
from .frozen_countersteer import FrozenCountersteer
from .native_identity import recorded
from . import human_demo
from .replay import save_replay
from .study import aggregate_trials, choose_action
from .train import implementation_hash
from .rewards import REWARD_PRESETS
from .track import CornerTrack


def corner_hash():
    h=hashlib.sha256(implementation_hash().encode())
    for name in ('corner_env.py','frozen_countersteer.py','train_corner.py','corner_teacher.py','corner_value.py','track.py','countersteer_v2.py',
                 'corner_metrics.py','human_demo.py'):
        h.update(Path(__file__).with_name(name).read_bytes())
    return recorded(h.hexdigest())


# v2: the reward is time + terminal pricing + shaping_weight x shaping; the weight is part of the task name.
TASKS={'countersteer_exit':'right_angle_frozen_countersteer_v2','race':'right_angle_race_exit_value_v2'}
SELECTION={'countersteer_exit':('mean_capped_seconds','Mean start-to-fixed-finish seconds; failures cost20s.'),
           'race':('mean_equivalent_seconds','Mean corner seconds plus a real-kernel 600m exit continuation; '
                   'failures cost 20s plus the reference continuation.')}
# Validation entries alternate (by bundle order) between checkpoint selection and the reported result.
ENTRY_SUBSETS=('validation','select','report','train')


def task_name(objective,track=None,shaping_weight=1.):
    return f'{TASKS[objective]}/shaping={validate_shaping_weight(shaping_weight)!r}'+(f'@{track.name}' if track is not None else '')


def track_identity(track):
    return {'name':track.name,'digest':track.digest} if track is not None else None


def entry_subset(track,subset):
    if subset not in ENTRY_SUBSETS:raise ValueError('Unknown entry subset')
    if subset=='train':return track.indices('train')
    validation=track.indices('validation')
    if subset=='validation':return validation
    chosen=validation[0 if subset=='select' else 1::2]
    if not chosen:raise ValueError('Too few validation entries to split selection from reporting')
    return chosen


def reset_options(track,index,subset='validation'):
    """Evaluation resets: authored corners alternate; corner tracks cycle through the subset's entries."""
    if track is None:return {'randomize':True,'corner_index':index%2}
    entries=entry_subset(track,subset) if track.indices('validation') else track.indices('train')
    return {'randomize':True,'entry_index':entries[index%len(entries)]}


def call_state(entry,course):
    state=entry['state'];turn=entry['turn']
    projection=course.project(state['position']['x'],state['position']['z'])
    target=min((s for s,_ in course.right_angle_corners),key=lambda s:abs((projection.s-s+course.length/2)%course.length-course.length/2))
    return {'hold_ticks':entry['hold_ticks'],'slip_degrees':-turn*math.degrees(slip_angle(state)),
            'yaw_degrees_per_second':turn*math.degrees(state['yawRate']),
            'speed_mps':math.hypot(state['velocity']['x'],state['velocity']['z']),'nitro_remaining':state['boostRemaining'],
            'vertex_offset_metres':(projection.s-target+course.length/2)%course.length-course.length/2}


def transition_audit(rows,calls):
    counts=Counter(r['transition_stage'] for r in rows)
    audit={'stages':{name:counts.get(name,0) for name in TRANSITION_STAGES},
           'rejected_requests':sum(r['countersteer_rejected'] for r in rows),
           'episodes_with_rejections':sum(r['countersteer_rejected']>0 for r in rows),
           'calls':len(calls),'qualified_exits':sum(r['countersteer_qualified_exits'] for r in rows)}
    for key in ('slip_degrees','yaw_degrees_per_second','speed_mps','nitro_remaining','vertex_offset_metres','hold_ticks'):
        values=[c[key] for c in calls]
        audit['call_'+key]={'mean':statistics.mean(values),'min':min(values),'max':max(values)} if values else None
    return audit


def evaluate(model,config,skill,seeds,temperature=None,record=False,reward_preset='gather',objective='countersteer_exit',track=None,
             shaping_weight=1.,subset='validation'):
    env=FrozenCornerEnv(config,skill,require_exit=True,record=record,diagnostics=True,reward_preset=reward_preset,
                        objective=objective,track=track,shaping_weight=shaping_weight);rows=[];frames=[];starts=[];calls=[]
    try:
        # Validation must not change the training actor's random stream.
        with torch.random.fork_rng(devices=[]):
            for i,seed in enumerate(seeds):
                torch.manual_seed(int(seed)+987654)
                obs,_=env.reset(seed=int(seed),options=reset_options(track,i,subset))
                done=False
                while not done:
                    action=choose_action(model,obs,True,temperature)
                    obs,_,term,trunc,info=env.step(action);done=term or trunc
                episode_calls=[call_state(entry,env.course) for entry in env.controller.starts]
                rows.append({'seed':int(seed),**info,'call_states':episode_calls});calls.extend(episode_calls)
                starts.extend({'seed':int(seed),**entry} for entry in env.controller.starts)
                if i==0:frames=env.frames.copy()
        return {'aggregate':{**aggregate_trials(rows,20.),**race_aggregate(rows)},'objective':objective,
                'entries':subset if track is not None else None,
                'transition_audit':transition_audit(rows,calls),'trials':rows,
                'temperature':temperature,'reachable_starts':starts},frames,env.course
    finally:env.close()


def checkpoint_metadata(config,skill,observations,seed,temperature=None,reward_preset='gather',milestones=False,
                        objective='countersteer_exit',track=None,shaping_weight=1.,selection_entries=None):
    return {'schema':2,'task':task_name(objective,track,shaping_weight),'objective':objective,'track':track_identity(track),
            'config_hash':configuration_hash({**config,'dt':1/60}),
            'implementation_hash':corner_hash(),'skill_fingerprint':skill.fingerprint,
            'observation_names':list(observations),'action_schema':list(ACTION_SCHEMA),
            'physics_hz':60,'decision_hz':20,'require_countersteer_exit':objective=='countersteer_exit','seed':seed,
            'selected_temperature':temperature,'reward_preset':reward_preset,'milestones':bool(milestones),
            'shaping_weight':validate_shaping_weight(shaping_weight),'shaping_terms':list(SHAPING_REWARD_KEYS)+['milestones'],
            'selection_objective':SELECTION[objective][1],'selection_entries':selection_entries}


def _collect(env,teacher,seeds,model,beta,rng,gamma,data):
    """Roll out a teacher/actor mixture; every visited state is labelled with the teacher action."""
    episodes=[]
    for i,seed in enumerate(seeds):
        options={'randomize':True} if env.track is not None else {'randomize':True,'corner_index':i%2}
        obs,_=env.reset(seed=int(seed),options=options);teacher.reset()
        done=False;rewards=[];start=len(data['x'])
        while not done:
            label=teacher.act(env);data['x'].append(obs);data['y'].append(label)
            action=label if model is None or rng.random()<beta else model.predict(obs,deterministic=True)[0]
            obs,reward,term,trunc,info=env.step(action);rewards.append(reward);done=term or trunc
        value=0.;discounted=[]
        for reward in reversed(rewards):value=reward+gamma*value;discounted.append(value)
        data['returns'].extend(reversed(discounted))
        episodes.append({'seed':int(seed),'is_success':info['is_success'],'segment_seconds':info['segment_seconds'],
                         'equivalent_seconds':info['equivalent_seconds'],'transition_stage':info['transition_stage'],
                         'decisions':len(data['x'])-start})
    return episodes


def _fit(policy,data,epochs,generator):
    policy.set_training_mode(True)
    x=torch.as_tensor(np.asarray(data['x']),dtype=torch.float32);y=torch.as_tensor(np.asarray(data['y']),dtype=torch.int64)
    target=torch.as_tensor(np.asarray(data['returns']),dtype=torch.float32)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-3);history=[]
    for epoch in range(epochs):
        order=torch.randperm(len(x),generator=generator);totals=[0.,0.]
        for batch in order.split(256):
            values,log_prob,_=policy.evaluate_actions(x[batch],y[batch])
            actor=-log_prob.mean();critic=torch.nn.functional.mse_loss(values.flatten(),target[batch])/100
            optimizer.zero_grad();(actor+critic).backward();optimizer.step()
            totals[0]+=actor.item()*len(batch);totals[1]+=critic.item()*len(batch)
        history.append({'epoch':epoch,'actor_nll':totals[0]/len(x),'critic_mse_scaled':totals[1]/len(x)})
    policy.set_training_mode(False)
    with torch.no_grad():
        predicted=policy.get_distribution(x).get_actions(deterministic=True)
    return history,float((predicted==y).all(dim=1).float().mean())


def critic_refit(model,config,skill,track,episodes,seed,epochs,reward_preset,milestones,gamma,objective='race',shaping_weight=1.):
    """Fit only the value network on Monte Carlo returns of the unchanged, sampling actor under this run's reward.

    A shaping step removes state-dependent return (e.g. the remaining progress credit); an inherited critic then
    overestimates by that amount and biases every advantage against progress until it re-learns.
    """
    env=FrozenCornerEnv(config,skill,require_exit=False,reward_preset=reward_preset,milestones=milestones,objective=objective,
                        track=track,shaping_weight=shaping_weight);x=[];g=[];outcomes=[]
    policy=model.policy;policy.set_training_mode(False)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            for i in range(episodes):
                obs,_=env.reset(seed=int(seed)+i);done=False;rewards=[]
                while not done:
                    x.append(obs);obs,reward,term,trunc,info=env.step(model.predict(obs,deterministic=False)[0])
                    rewards.append(reward);done=term or trunc
                value=0.;returns=[]
                for reward in reversed(rewards):value=reward+gamma*value;returns.append(value)
                g.extend(reversed(returns));outcomes.append(info['equivalent_seconds'])
    finally:env.close()
    inputs=torch.as_tensor(np.asarray(x),dtype=torch.float32);targets=torch.as_tensor(np.asarray(g),dtype=torch.float32)
    critic=[*policy.mlp_extractor.value_net.parameters(),*policy.value_net.parameters()]
    def bias_mse():
        with torch.no_grad():error=policy.predict_values(inputs).flatten()-targets
        return float(error.mean()),float((error*error).mean())
    before=bias_mse();optimizer=torch.optim.Adam(critic,lr=1e-3);generator=torch.Generator().manual_seed(int(seed))
    for _ in range(epochs):
        for batch in torch.randperm(len(inputs),generator=generator).split(256):
            loss=torch.nn.functional.mse_loss(policy.predict_values(inputs[batch]).flatten(),targets[batch])
            optimizer.zero_grad();loss.backward();optimizer.step()
    after=bias_mse()
    return {'controller':'unchanged actor (sampling), value network only','entries':'train (randomized resets)',
            'seeds':[int(seed),int(seed)+episodes-1],'episodes':episodes,'decisions':len(x),'epochs':epochs,
            'shaping_weight':shaping_weight,'mean_equivalent_seconds':statistics.mean(outcomes),
            'value_bias_before':before[0],'value_mse_before':before[1],'value_bias_after':after[0],'value_mse_after':after[1]}


def human_warmstart(model,config,skill,track,replay,perturbations,seed,epochs,reward_preset,milestones,gamma,
                    objective='race',shaping_weight=1.):
    """Behaviour-clone the actor on the user's recorded inputs (training entries only) and fit the critic on
    the returns those rollouts earned under this run's reward. No DAgger: there is no expert for unvisited states."""
    if track is None or perturbations<0:raise ValueError('Human warm start needs a corner track and non-negative perturbations')
    ticks,digest=human_demo.load_replay(replay)
    env=FrozenCornerEnv(config,skill,require_exit=True,reward_preset=reward_preset,milestones=milestones,objective=objective,
                        track=track,shaping_weight=shaping_weight)
    data={'x':[],'y':[],'returns':[]}
    try:episodes=human_demo.collect(env,track,ticks,perturbations,seed,gamma,data)
    finally:env.close()
    if not data['x']:raise ValueError('No successful human rollout to imitate')
    history,agreement=_fit(model.policy,data,epochs,torch.Generator().manual_seed(int(seed)))
    success=[e for e in episodes if e['is_success']]
    mean=lambda key,items:statistics.mean(e[key] for e in items) if items else None
    return {'controller':'user replay inputs, 20Hz sample-and-hold through FrozenCornerEnv (not PPO)',
            'replay_sha256':digest,'entries':'train','dagger_rounds':0,'perturbations_per_entry':perturbations,
            'seeds':[seed,seed+len(episodes)-1],'episodes':len(episodes),'successes':len(success),
            'mean_equivalent_seconds':mean('equivalent_seconds',episodes),
            'fixed_start_mean_equivalent_seconds':mean('equivalent_seconds',[e for e in episodes if not e['perturbed']]),
            'mean_success_collisions':mean('collisions',success),'decisions':len(data['x']),'epochs':epochs,
            'greedy_action_agreement':agreement,'loss_history':history,'rollouts':episodes}


def teacher_warmstart(model,config,skill,params,seeds,epochs,reward_preset,milestones,gamma,dagger_rounds=0,
                      objective='countersteer_exit',track=None,shaping_weight=1.):
    """Behaviour-clone the actor and fit the critic on scripted-driver returns before PPO.

    Optional DAgger rounds roll out on fresh consecutive seeds after the demonstrations;
    the teacher share halves each round.
    """
    env=FrozenCornerEnv(config,skill,require_exit=True,reward_preset=reward_preset,milestones=milestones,objective=objective,
                        track=track,shaping_weight=shaping_weight)
    teacher=CornerTeacher(params);data={'x':[],'y':[],'returns':[]};rounds=[]
    rng=np.random.default_rng(int(seeds[0]));generator=torch.Generator().manual_seed(int(seeds[0]))
    count=len(seeds);first=int(seeds[0])
    try:
        for round_index in range(dagger_rounds+1):
            beta=1. if round_index==0 else .5**round_index
            round_seeds=range(first+round_index*count,first+(round_index+1)*count)
            episodes=_collect(env,teacher,round_seeds,model if round_index else None,beta,rng,gamma,data)
            history,agreement=_fit(model.policy,data,epochs,generator)
            rounds.append({'round':round_index,'teacher_probability':beta,'seeds':[round_seeds[0],round_seeds[-1]],
                           'rollout_successes':sum(e['is_success'] for e in episodes),'episodes':episodes,
                           'decisions_total':len(data['x']),'greedy_action_agreement':agreement,'loss_history':history})
    finally:env.close()
    return {'controller':'scripted reference driver (not PPO)','params':asdict(params),
            'seeds':[first,first+(dagger_rounds+1)*count-1],'episodes':count*(dagger_rounds+1),
            'teacher_successes':rounds[0]['rollout_successes'],'decisions':len(data['x']),'epochs':epochs,
            'dagger_rounds':dagger_rounds,'greedy_action_agreement':rounds[-1]['greedy_action_agreement'],
            'rounds':rounds}


def load_corner_policy(path,config,skill,track=None):
    path=Path(path);metadata=json.loads(path.with_suffix('.json').read_text())
    objective=metadata.get('objective','countersteer_exit')
    if objective not in OBJECTIVES:raise ValueError('Unknown corner checkpoint objective')
    if 'shaping_weight' not in metadata:raise ValueError('Corner checkpoint predates the shaping-weight reward identity')
    weight=validate_shaping_weight(metadata['shaping_weight'])
    probe=FrozenCornerEnv(config,skill,reward_preset=metadata['reward_preset'],milestones=metadata.get('milestones',False),
                          objective=objective,track=track,shaping_weight=weight)
    try:
        if (metadata['task']!=task_name(objective,track,weight) or metadata.get('track')!=track_identity(track)
                or metadata['implementation_hash']!=corner_hash()
                or metadata['config_hash']!=configuration_hash({**config,'dt':1/60})
                or metadata['skill_fingerprint']!=skill.fingerprint
                or metadata['observation_names']!=list(probe.observation_names)
                or metadata['action_schema']!=list(ACTION_SCHEMA) or metadata['physics_hz']!=60 or metadata['decision_hz']!=20):
            raise ValueError('Corner checkpoint physics, policy or schema mismatch')
        model=PPO.load(path,device='cpu')
        if model.observation_space.shape!=probe.observation_space.shape or not np.array_equal(model.action_space.nvec,probe.action_space.nvec):
            raise ValueError('Invalid corner policy spaces')
        return model,{**metadata,'objective':objective}
    finally:probe.close()


class CornerCallback(BaseCallback):
    def __init__(self,config,skill,output,seed,period,validation_seed,episodes,observations,reward_preset='gather',milestones=False,
                 objective='countersteer_exit',track=None,shaping_weight=1.,subset='select'):
        super().__init__();self.config=config;self.skill=skill;self.output=output;self.seed=seed
        self.period=period;self.next_check=period;self.validation_seed=validation_seed;self.count=episodes
        self.observations=observations;self.best=float('inf');self.history=[];self.completed=[]
        self.reward_preset=reward_preset;self.milestones=bool(milestones);self.implementation=corner_hash()
        self.objective=objective;self.score_key=SELECTION[objective][0];self.track=track
        self.shaping_weight=validate_shaping_weight(shaping_weight)
        self.subset=subset if track is not None else None
        incumbent=output/'best.json'
        if incumbent.exists():
            saved=json.loads(incumbent.read_text())
            if (saved['implementation_hash']!=self.implementation or saved['skill_fingerprint']!=skill.fingerprint
                    or saved['config_hash']!=configuration_hash({**config,'dt':1/60})
                    or saved['reward_preset']!=reward_preset or saved.get('milestones',False)!=self.milestones
                    or saved.get('objective','countersteer_exit')!=objective or saved.get('track')!=track_identity(track)
                    or saved.get('shaping_weight')!=self.shaping_weight or saved.get('selection_entries')!=self.subset
                    or saved['validation_seed']!=validation_seed
                    or saved['validation']['episodes']!=episodes or not (output/'best.zip').exists()):
                raise ValueError('Existing incumbent uses different validation/configuration; use a new output directory')
            self.best=saved['validation'][self.score_key]
            history=output/'validation-history.json'
            if history.exists():self.history=json.loads(history.read_text())

    def _on_step(self):
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if done:self.completed.append({k:info.get(k) for k in ('is_success','reason','segment_seconds','elapsed_seconds',
                'require_countersteer_exit','countersteer_calls','countersteer_rejected','countersteer_qualified_exits',
                'nitro_used','small_boost_used','collisions','transition_stage','window_ticks','milestones_paid',
                'equivalent_seconds','exit_continuation_seconds','nitro_gathered_bottles','rapid_retriggers','shaping_weight')})
        if self.num_timesteps>=self.next_check:
            self.validate();self.next_check=self.num_timesteps+self.period
        return True

    def validate(self):
        if corner_hash()!=self.implementation:raise RuntimeError('Training source changed during this run')
        for temperature in (None,.5):
            report,_,_=evaluate(self.model,self.config,self.skill,range(self.validation_seed,self.validation_seed+self.count),temperature,
                                reward_preset=self.reward_preset,objective=self.objective,track=self.track,
                                shaping_weight=self.shaping_weight,subset=self.subset or 'validation')
            a=report['aggregate'];score=a[self.score_key]
            row={'steps':self.num_timesteps,'temperature':temperature,**a,
                 'transition_stages':report.get('transition_audit',{}).get('stages')};self.history.append(row)
            print('CORNER_VALIDATION '+json.dumps(row),flush=True)
            if score<self.best:
                self.best=score;path=self.output/'best.zip';self.model.save(path)
                metadata=checkpoint_metadata(self.config,self.skill,self.observations,self.seed,temperature,self.reward_preset,self.milestones,
                                             self.objective,self.track,self.shaping_weight,self.subset)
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
    p.add_argument('--milestones',action='store_true',help='One-time bounded transition milestones (training reward only)')
    p.add_argument('--teacher-episodes',type=int,default=0,help='Scripted-driver episodes for actor/critic warm start')
    p.add_argument('--teacher-params',type=json.loads,default={});p.add_argument('--teacher-epochs',type=int,default=30)
    p.add_argument('--teacher-seed',type=int,default=200000);p.add_argument('--teacher-dagger',type=int,default=0)
    p.add_argument('--learning-rate',type=float,default=3e-4)
    p.add_argument('--ent-coef',type=float,default=.01)
    p.add_argument('--objective',choices=OBJECTIVES,default='countersteer_exit',
                   help='race: exit priced by a real-kernel continuation; no mandatory countersteer exit')
    p.add_argument('--track',type=Path,help='Local corner-track bundle: variable-width course and real entry states')
    p.add_argument('--shaping-weight',type=float,default=1.,help='Scale of every shaping term; 0 trains on time and terminal pricing only')
    p.add_argument('--shaping-step',action='store_true',help='Resume a checkpoint under a strictly lower shaping weight (staged phase-out)')
    p.add_argument('--selection-entries',choices=('select','validation'),default='select',
                   help='Corner-track entries used to select checkpoints; "select" keeps the "report" half unseen')
    p.add_argument('--evaluation-entries',choices=ENTRY_SUBSETS,default='report',help='Corner-track entries for --eval-only')
    p.add_argument('--human-replay',type=Path,help='Recorded user inputs for an actor/critic warm start on training entries')
    p.add_argument('--human-perturbations',type=int,default=7,help='Randomized-reset rollouts per training entry besides the fixed one')
    p.add_argument('--human-seed',type=int,default=300000);p.add_argument('--human-epochs',type=int,default=30)
    p.add_argument('--critic-refit-episodes',type=int,default=0,
                   help='On resume, fit only the critic on this many episodes of the unchanged actor under the new reward')
    p.add_argument('--critic-refit-seed',type=int,default=400000);p.add_argument('--critic-refit-epochs',type=int,default=30)
    p.add_argument('--vec-env',choices=('dummy','batch'),default='dummy',
                   help='batch: PPO rollouts from the batched C++ environment (validation/evaluation keep the Python environment)')
    p.add_argument('--batch-precision',choices=('float64','float32'),default='float64',
                   help='float64 reproduces the Python environment bit for bit; float32 is the CPU reference of the GPU build')
    p.add_argument('--skill-inference',choices=('torch','exact','numpy'),default='torch',help='Frozen-skill inference in the batch')
    args=p.parse_args()
    if args.critic_refit_episodes<0 or args.critic_refit_epochs<=0 or (args.critic_refit_episodes and not args.resume):
        p.error('Critic refit needs --resume, non-negative episodes and positive epochs')
    try:validate_shaping_weight(args.shaping_weight)
    except ValueError as error:p.error(str(error))
    if args.human_replay and (args.teacher_episodes or args.resume or not args.track or args.human_perturbations<0 or args.human_epochs<=0):
        p.error('Human warm start needs a corner track and a fresh policy, and excludes the teacher warm start')
    if args.shaping_step and not args.resume:p.error('--shaping-step continues an existing checkpoint')
    if (min(args.steps,args.checkpoint_period,args.validation_episodes,args.envs,args.threads,args.episodes)<=0 or args.warmup_steps<0
            or args.envs>(32 if args.vec_env=='dummy' else 4096)):
        p.error('Positive bounded training/evaluation counts required')
    if (args.teacher_episodes<0 or args.teacher_epochs<=0 or args.teacher_dagger<0 or (args.teacher_dagger and not args.teacher_episodes)
            or not args.learning_rate>0 or args.ent_coef<0):p.error('Invalid warm-start or optimizer settings')
    if args.teacher_episodes and args.resume:p.error('Teacher warm start only applies to a fresh policy')
    if args.eval_only and not args.resume:p.error('--eval-only requires --resume')
    torch.set_num_threads(args.threads);config=load_config(args.config);skill=FrozenCountersteer.load(args.skill,config)
    track=CornerTrack.load(args.track) if args.track else None
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.eval_only and not args.resume and any(args.output.glob('*.zip')):p.error('Training output already has checkpoints; resume explicitly or use a new directory')
    if args.eval_only:
        model,metadata=load_corner_policy(args.resume,config,skill,track)
        report,frames,course=evaluate(model,config,skill,range(args.evaluation_seed,args.evaluation_seed+args.episodes),metadata['selected_temperature'],True,
                                      metadata['reward_preset'],metadata['objective'],track,metadata['shaping_weight'],args.evaluation_entries)
        report['checkpoint_manifest']=metadata;(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        save_replay(args.output/'replay.html',course,frames,{'stage':'right_angle','evaluation':report['aggregate']},collider=config['collider'])
        print(json.dumps({'aggregate':report['aggregate'],'transition_audit':report['transition_audit']},indent=2));return
    manifest_path=args.output/'run-manifest.json'
    manifest=run_manifest(args,config,skill,track)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    def terminate(signum,_frame):raise KeyboardInterrupt(f'signal {signum}')
    for number in (signal.SIGTERM,signal.SIGHUP):signal.signal(number,terminate)
    try:
        summary=train(args,config,skill,track)
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                        finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),error=traceback.format_exc())
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n');raise
    manifest.update(status='completed',finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                    best_validation_seconds=summary['best_validation_seconds'])
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')


def check_resume_reward(metadata,reward_preset,milestones,objective,shaping_weight,shaping_step):
    """A checkpoint continues under its own reward, or explicitly one shaping step lower (never higher)."""
    if metadata['reward_preset']!=reward_preset or metadata.get('milestones',False)!=milestones or metadata['objective']!=objective:
        raise ValueError('Resume reward preset, milestone shaping or objective differs')
    previous=metadata['shaping_weight']
    if shaping_step and not shaping_weight<previous:raise ValueError('--shaping-step requires a strictly lower shaping weight')
    if not shaping_step and shaping_weight!=previous:
        raise ValueError(f'Checkpoint was trained at shaping weight {previous}; pass --shaping-step to continue at a lower weight')


def resume_lineage(path):
    path=Path(path);metadata=json.loads(path.with_suffix('.json').read_text())
    return {'checkpoint':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'task':metadata.get('task'),
            'shaping_weight':metadata.get('shaping_weight'),'model_timesteps':metadata.get('model_timesteps'),
            'validation':metadata.get('validation'),'selection_entries':metadata.get('selection_entries')}


def run_manifest(args,config,skill,track=None):
    root=Path(__file__).resolve().parents[2]
    def git(*command):
        try:return subprocess.run(['git',*command],cwd=root,capture_output=True,text=True,check=True).stdout.strip()
        except (OSError,subprocess.CalledProcessError):return None
    human=None
    if args.human_replay:
        rollouts=len(track.indices('train'))*(args.human_perturbations+1)
        human=[args.human_seed,args.human_seed+rollouts-1]
    return {'status':'running','started':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'command':sys.argv,
            'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'source_root':str(root),'git_commit':git('rev-parse','HEAD'),'git_dirty':bool(git('status','--porcelain','--untracked-files=no')),
            'implementation_hash':corner_hash(),'config_hash':configuration_hash({**config,'dt':1/60}),
            'skill_fingerprint':skill.fingerprint,'track':track_identity(track),
            'task':task_name(args.objective,track,args.shaping_weight),'shaping_weight':args.shaping_weight,
            'selection_entries':args.selection_entries if track is not None else None,
            'selection_entry_indices':list(entry_subset(track,args.selection_entries)) if track is not None else None,
            'lineage':resume_lineage(args.resume) if args.resume else None,
            'seeds':{'policy':args.seed,'validation':[args.validation_seed,args.validation_seed+args.validation_episodes-1],
                     'teacher':([args.teacher_seed,args.teacher_seed+args.teacher_episodes*(args.teacher_dagger+1)-1]
                                if args.teacher_episodes else None),'human':human,
                     'critic_refit':([args.critic_refit_seed,args.critic_refit_seed+args.critic_refit_episodes-1]
                                     if args.critic_refit_episodes else None),
                     'training_resets':'SB3 DummyVecEnv seeded from the policy seed; randomized starts'}}


def training_vec_env(args,config,skill,track,milestones,objective,weight):
    """Python FrozenCornerEnv instances (default), or the batched C++ environment (opt-in, same task semantics)."""
    if getattr(args,'vec_env','dummy')=='batch':
        from .batch_vec_env import BatchCornerVecEnv
        return BatchCornerVecEnv(config,skill,args.envs,track=track,reward_preset=args.reward_preset,milestones=milestones,objective=objective,
                                 shaping_weight=weight,require_exit=False,precision=args.batch_precision,skill_inference=args.skill_inference)
    return DummyVecEnv([lambda:Monitor(FrozenCornerEnv(config,skill,require_exit=False,reward_preset=args.reward_preset,milestones=milestones,
                                                       objective=objective,track=track,shaping_weight=weight))
                        for _ in range(args.envs)])


def train(args,config,skill,track=None):
    milestones=args.milestones;objective=args.objective;weight=args.shaping_weight
    probe=FrozenCornerEnv(config,skill,reward_preset=args.reward_preset,milestones=milestones,objective=objective,track=track,shaping_weight=weight)
    check_env(probe,warn=True);observations=probe.observation_names;probe.close()
    vec=training_vec_env(args,config,skill,track,milestones,objective,weight);vec.seed(args.seed)
    if args.resume:
        model,metadata=load_corner_policy(args.resume,config,skill,track)
        check_resume_reward(metadata,args.reward_preset,milestones,objective,weight,args.shaping_step)
        model.set_env(vec)
        if args.critic_refit_episodes:
            refit=critic_refit(model,config,skill,track,args.critic_refit_episodes,args.critic_refit_seed,args.critic_refit_epochs,
                               args.reward_preset,milestones,model.gamma,objective,weight)
            (args.output/'critic-refit.json').write_text(json.dumps(refit,indent=2)+'\n')
            print('CORNER_CRITIC_REFIT '+json.dumps(refit),flush=True)
    else:
        model=PPO('MlpPolicy',vec,device='cpu',seed=args.seed,n_steps=128,batch_size=128,n_epochs=4,gamma=.995,
                  learning_rate=args.learning_rate,ent_coef=args.ent_coef,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]}},verbose=1)
    started=time.perf_counter()
    callback=CornerCallback(config,skill,args.output,args.seed,args.checkpoint_period,args.validation_seed,args.validation_episodes,
                            observations,args.reward_preset,milestones,objective,track,weight,args.selection_entries)
    warmstart=None
    if args.teacher_episodes:
        warmstart=teacher_warmstart(model,config,skill,TeacherParams(**args.teacher_params),
                                    range(args.teacher_seed,args.teacher_seed+args.teacher_episodes),args.teacher_epochs,
                                    args.reward_preset,milestones,model.gamma,args.teacher_dagger,objective,track,weight)
        (args.output/'teacher-warmstart.json').write_text(json.dumps(warmstart,indent=2)+'\n')
        print('CORNER_TEACHER '+json.dumps({**{k:v for k,v in warmstart.items() if k!='rounds'},
              'rounds':[{k:r[k] for k in ('round','teacher_probability','rollout_successes','greedy_action_agreement')} for r in warmstart['rounds']]}),flush=True)
    if args.human_replay:
        warmstart=human_warmstart(model,config,skill,track,args.human_replay,args.human_perturbations,args.human_seed,args.human_epochs,
                                  args.reward_preset,milestones,model.gamma,objective,weight)
        (args.output/'human-warmstart.json').write_text(json.dumps(warmstart,indent=2)+'\n')
        print('CORNER_HUMAN '+json.dumps({k:v for k,v in warmstart.items() if k not in ('rollouts','loss_history')}),flush=True)
    if args.resume or warmstart:
        callback.init_callback(model);callback.validate() # Record the starting policy before any PPO update.
    if args.warmup_steps and not args.resume:model.learn(args.warmup_steps)
    vec.env_method('set_required_exit',True)
    # Start the constrained phase at episode boundaries, preserving native legal starts.
    model._last_obs=vec.reset();model._last_episode_starts=np.ones(args.envs,dtype=bool)
    callback.next_check=model.num_timesteps+args.checkpoint_period
    model.learn(args.steps,callback=callback,reset_num_timesteps=False)
    callback.validate();model.save(args.output/'final.zip')
    metadata=checkpoint_metadata(config,skill,observations,args.seed,reward_preset=args.reward_preset,milestones=milestones,
                                 objective=objective,track=track,shaping_weight=weight,selection_entries=callback.subset)
    metadata['model_timesteps']=model.num_timesteps
    (args.output/'final.json').write_text(json.dumps(metadata,indent=2)+'\n')
    summary={'wall_seconds':time.perf_counter()-started,'seed':args.seed,'warmup_steps':0 if args.resume else args.warmup_steps,
             'constrained_steps':args.steps,'milestones':milestones,'objective':objective,'shaping_weight':weight,
             'teacher_warmstart':bool(args.teacher_episodes),'human_warmstart':bool(args.human_replay),
             'best_validation_seconds':callback.best,'validation_history':callback.history,
             'training_episodes':callback.completed,'skill_fingerprint_before':skill.fingerprint,
             'skill_fingerprint_after':FrozenCountersteer.load(args.skill,config).fingerprint}
    (args.output/'training.json').write_text(json.dumps(summary,indent=2)+'\n');vec.close()
    print('CORNER_TRAINING '+json.dumps({k:v for k,v in summary.items() if k not in ('training_episodes','validation_history')}),flush=True)
    return summary


if __name__=='__main__':main()
