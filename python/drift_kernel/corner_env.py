"""20Hz corner decisions with an immutable 60Hz countersteer subpolicy."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from .countersteer import require_orbit, slip_angle
from .env import DriftEnv, configuration_hash
from .replay import frame
from .rewards import CORNER_ZONE_METRES, corner_line_score
from .study import METRICS, measure_state


class _TelemetrySimulation:
    """Retain the native result consumed by DriftEnv without changing its step."""
    def __init__(self,native):self.native=native;self.telemetry={}
    def __getattr__(self,name):return getattr(self.native,name)
    def step(self,*args,**kwargs):
        result=self.native.step(*args,**kwargs);self.telemetry=result['telemetry'];return result


class _TickEnv(DriftEnv):
    suppress_observation=False
    def _observation(self):
        # The outer actor sees one observation per three native ticks.
        return None if self.suppress_observation else super()._observation()


class CountersteerControl:
    FIELDS=('hold_left','neutral_left','turn','calls','completed','rejected','native_return_ticks','current_return_ticks','duration_ticks')
    def __init__(self,skill,params):
        self.skill,self.params=skill,params
        for name in self.FIELDS:setattr(self,name,0)
        self.starts=[]

    @property
    def active(self):return self.hold_left>0 or self.neutral_left>0

    def drift_turn(self,state):
        turn=state.get('lastDriftSteer',0)
        return int(turn) if turn in (-1,1) else 0

    def return_attempt(self,state,action):
        trigger=.17000000178813934 if state['triggerType'] in (2,4) else self.params['triggerDuration']
        steer=int(action[0])-1
        if state['phase']=='grip' or state['driftTime']+1/60<trigger or not action[2] or not steer:return False
        opposite=self.drift_turn(state)!=0 and steer==-self.drift_turn(state)
        # Native returnSteer/returnDirection may survive a previous completed drift.
        # Match both driftReturn branches, including a same-direction inherited return.
        angle=slip_angle(state);rs=state['returnSteer'];rd=state['returnDirection']
        inherited=((steer==-1 and rs>0) or (steer==1 and rd==-1 and rs<0)) if angle<0 else (
            (steer==1 and rs<0) or (steer==-1 and rd==1 and rs>0))
        return opposite or inherited

    def mature(self,state):
        trigger=.17000000178813934 if state['triggerType'] in (2,4) else self.params['triggerDuration']
        return (state['grounded'] and state['phase'] in ('slip','released','held') and state['forceSlip']
                and state['driftTime']>trigger+self.params['minDriftDuration'] and self.drift_turn(state)!=0)

    def available_ticks(self,state):
        if self.active or not self.mature(state):return 0
        turn=self.drift_turn(state);angle=-turn*math.degrees(slip_angle(state))
        speed=math.hypot(state['velocity']['x'],state['velocity']['z'])
        if not 8<=angle<=55 or not 45<=speed<=80 or abs(math.degrees(state['yawRate']))>90:return 0
        ticks=self.skill.ticks(state,turn,self.params)
        # The skill's uninterrupted-nitro assumption must be true without gifting clocks/bottles.
        return ticks if state['boostRemaining']>=(ticks+30+1)/60 else 0

    def command(self,state,requested):
        action=list(requested)
        if not self.active and self.return_attempt(state,action):
            ticks=self.available_ticks(state)
            if ticks:
                self.hold_left=ticks;self.neutral_left=30;self.turn=self.drift_turn(state)
                self.duration_ticks=ticks;self.current_return_ticks=0;self.calls+=1
                self.starts.append({'state':copy.deepcopy(state),'turn':self.turn,'hold_ticks':ticks})
            else:
                # The driving actor cannot silently relearn a different opposite+I duration.
                action[2]=0;self.rejected+=1
        if self.active:
            action[0]=1-self.turn if self.hold_left else 1
            action[1]=0;action[2]=int(self.hold_left>0)
        return action

    def advance(self,telemetry):
        finished=False
        if self.hold_left:
            count=int(bool(telemetry.get('driftReturning')))
            self.native_return_ticks+=count;self.current_return_ticks+=count;self.hold_left-=1
        elif self.neutral_left:
            self.neutral_left-=1
            if self.neutral_left==0:self.completed+=1;finished=True
        return finished

    def snapshot(self):return {**{k:getattr(self,k) for k in self.FIELDS},'starts':copy.deepcopy(self.starts)}

    def validate(self,saved):
        if set(saved)!=set(self.FIELDS)|{'starts'}:raise ValueError('Invalid controller snapshot fields')
        for name in self.FIELDS:
            x=saved[name]
            if isinstance(x,bool) or not isinstance(x,int) or (name=='turn' and x not in (-1,0,1)) or (name!='turn' and not 0<=x<=100000):
                raise ValueError('Invalid controller counter')
        if saved['hold_left']>90 or saved['neutral_left']>30 or saved['duration_ticks']>90:
            raise ValueError('Invalid controller timing')
        if (saved['hold_left'] and saved['neutral_left']!=30) or (saved['hold_left']+saved['neutral_left']>0 and saved['turn']==0):
            raise ValueError('Inconsistent controller timing')
        if saved['completed']>saved['calls'] or not isinstance(saved['starts'],list) or len(saved['starts'])!=saved['calls']:
            raise ValueError('Invalid controller history')

    def restore(self,saved):
        self.validate(saved)
        for name in self.FIELDS:setattr(self,name,saved[name])
        self.starts=copy.deepcopy(saved['starts'])


TRANSITION_STAGES=('no_zone_drift','no_apex_drag','never_available','available_not_called',
                   'called_not_qualified','qualified_not_finished','complete')
# One-time per episode; each event pays at most once, so repeated presses or loitering cannot farm them.
MILESTONES={'zone_drift':1.,'apex_drag':2.,'window':2.,'qualified_call':3.,'qualified_exit':5.}


class FrozenCornerEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,config,skill,require_exit=True,record=False,diagnostics=False,reward_preset='gather',milestones=False):
        super().__init__();require_orbit(config)
        if skill.manifest['config_hash']!=configuration_hash({**config,'dt':1/60}):raise ValueError('Skill configuration mismatch')
        self.base=_TickEnv(config,stage='right_angle',decision_hz=60,reward_preset=reward_preset)
        self.base.sim=_TelemetrySimulation(self.base.sim)
        self.config=self.base.config;self.course=self.base.course;self.skill=skill
        self.controller=CountersteerControl(skill,self.config['parameters'])
        self.action_space=self.base.action_space;self.record=record;self.frames=[]
        self.diagnostics=bool(diagnostics or record);self.milestones=bool(milestones)
        self.require_exit=self.next_require_exit=bool(require_exit)
        self.drag_seen=False;self.return_drag_qualified=False;self.qualified_exits=0;self.constraint_cost=0.;self.metrics=dict.fromkeys(METRICS,0.)
        self._reset_transition()
        self.line_distance=self.line_squared_error=0.;self.last_info={};self.done=True
        self.observation_names=(*self.base.observation_names,'countersteer_hold','countersteer_neutral',
            'countersteer_available','countersteer_completed','drag_seen_at_apex','requires_countersteer_exit')
        self.observation_space=gym.spaces.Box(-10.,10.,shape=(len(self.observation_names),),dtype=np.float32)
        self.fingerprint=configuration_hash({'base':self.base.environment_hash,'skill':skill.fingerprint,
            'wrapper':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'diagnostics':self.diagnostics,
            'milestones':self.milestones})

    @property
    def state(self):return self.base.state

    def set_required_exit(self,value):self.next_require_exit=bool(value)

    def _reset_transition(self):
        self.zone_drift_seen=self.drag_seen_ever=False;self.window_ticks=0
        self.milestones_paid=[];self.milestone_reward=0.

    def _milestone(self,name):
        if not self.milestones or name in self.milestones_paid:return 0.
        self.milestones_paid.append(name);self.milestone_reward+=MILESTONES[name];return MILESTONES[name]

    def transition_stage(self,success):
        if success:return 'complete'
        if self.qualified_exits:return 'qualified_not_finished'
        if self.controller.calls:return 'called_not_qualified'
        if self.window_ticks:return 'available_not_called'
        if self.drag_seen_ever:return 'never_available'
        return 'no_apex_drag' if self.zone_drift_seen else 'no_zone_drift'

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.base.reset(seed=seed,options=options)
        self.require_exit=self.next_require_exit;self.controller=CountersteerControl(self.skill,self.config['parameters'])
        self.drag_seen=False;self.return_drag_qualified=False;self.qualified_exits=0;self.constraint_cost=0.;self.metrics=dict.fromkeys(METRICS,0.)
        self._reset_transition()
        self.line_distance=self.line_squared_error=0.;self.done=False
        self.last_info=self._info(self.base._info())
        self.frames=[frame(self.state,self.last_info)] if self.record else []
        return self._observation(),self.last_info

    def _observation(self):
        extra=[self.controller.hold_left/90,self.controller.neutral_left/30,
               float(self.controller.available_ticks(self.state)>0),float(self.qualified_exits>0),
               float(self.drag_seen),float(self.require_exit)]
        return np.concatenate((self.base._observation(),np.asarray(extra,np.float32)))

    def _info(self,base):
        info=dict(base);info.update(self.metrics)
        info.update(countersteer_calls=self.controller.calls,countersteer_completed=self.controller.completed,
                    countersteer_qualified_exits=self.qualified_exits,countersteer_rejected=self.controller.rejected,
                    native_return_ticks=self.controller.native_return_ticks,require_countersteer_exit=self.require_exit,
                    drag_seen_at_apex=self.drag_seen,skill_fingerprint=self.skill.fingerprint,
                    line_distance=self.line_distance,line_squared_error=self.line_squared_error,
                    nitro_collected=self.state['nitroCollected'],zone_drift_seen=self.zone_drift_seen,
                    drag_seen_ever=self.drag_seen_ever,window_ticks=self.window_ticks,
                    milestones_paid=list(self.milestones_paid),
                    transition_stage=self.transition_stage(bool(base.get('is_success'))))
        info['reward_totals']={**base['reward_totals'],'exit_constraint':self.constraint_cost,'milestones':self.milestone_reward}
        return info

    def step(self,action):
        if self.done:raise RuntimeError('Reset before stepping a finished corner')
        a=np.asarray(action)
        if a.shape!=(5,) or not np.all(np.isfinite(a)) or not np.all(a==np.floor(a)) or not self.action_space.contains(a.astype(np.int64)):
            raise ValueError('Expected five valid integer controls')
        reward=0.;terminated=truncated=False;info=None
        for _ in range(3):
            previous=self.state;water=self.base.ledger.high_water
            if previous['phase']=='grip' and not self.controller.active:self.drag_seen=False
            calls=self.controller.calls
            effective=self.controller.command(previous,a.astype(np.int64).tolist())
            if self.controller.calls>calls:
                self.return_drag_qualified=self.drag_seen
                if self.drag_seen:reward+=self._milestone('qualified_call')
            self.base.suppress_observation=True
            try:_,r,terminated,truncated,base_info=self.base.step(effective)
            finally:self.base.suppress_observation=False
            reward+=r
            if not self.controller.active and self.state['retriggers']>previous['retriggers']:self.drag_seen=False
            if self.diagnostics:
                for key,value in measure_state(self.course,self.base.projection,previous,self.state,effective,
                        self.config['parameters'],self.config['collider'],1/60).items():self.metrics[key]+=value
            moved=math.hypot(self.state['position']['x']-previous['position']['x'],self.state['position']['z']-previous['position']['z'])
            credit=min(moved,max(0.,self.base.ledger.high_water-water))
            if self.diagnostics:
                _,offset,error=corner_line_score(self.course,self.base.projection)
                if offset is not None:
                    self.line_distance+=credit;self.line_squared_error+=error*error*credit
            target=self.course.right_angle_corners[base_info['target_corner_index']][0]
            target_offset=(self.base.projection.s-target+self.course.length/2)%self.course.length-self.course.length/2
            released_drift=(not effective[2] and self.controller.mature(self.state) and self.state['phase'] in ('slip','released'))
            if released_drift and abs(target_offset)<=CORNER_ZONE_METRES and not self.controller.active:
                self.zone_drift_seen=True;reward+=self._milestone('zone_drift')
            if abs(target_offset)<=10 and credit>0 and released_drift:
                self.drag_seen=self.drag_seen_ever=True;reward+=self._milestone('apex_drag')
            if self.drag_seen and not self.controller.active and self.controller.available_ticks(self.state):
                self.window_ticks+=1;reward+=self._milestone('window')
            completed=self.controller.advance(self.base.sim.telemetry)
            if completed and self.controller.current_return_ticks>0 and self.return_drag_qualified and target_offset>=0:
                self.qualified_exits+=1;reward+=self._milestone('qualified_exit')
            if base_info['is_success'] and self.require_exit and not self.qualified_exits:
                self.constraint_cost-=120.;reward-=120.
                base_info={**base_info,'is_success':False,'reason':'missing_countersteer_exit'}
            info=self._info(base_info)
            if self.record:
                item=frame(self.state,info,effective);item.update(countersteer_hold=self.controller.hold_left,
                    countersteer_neutral=self.controller.neutral_left,segment_seconds=info['segment_seconds'])
                self.frames.append(item)
            if terminated or truncated:break
        self.done=terminated or truncated;self.last_info=info
        return self._observation(),float(reward),terminated,truncated,info

    def snapshot(self):
        return copy.deepcopy({'fingerprint':self.fingerprint,'base':self.base.snapshot(),'controller':self.controller.snapshot(),
            'require_exit':self.require_exit,'next_require_exit':self.next_require_exit,'drag_seen':self.drag_seen,
            'return_drag_qualified':self.return_drag_qualified,
            'qualified_exits':self.qualified_exits,'constraint_cost':self.constraint_cost,'metrics':self.metrics,
            'line_distance':self.line_distance,'line_squared_error':self.line_squared_error,'done':self.done,'last_info':self.last_info,
            'zone_drift_seen':self.zone_drift_seen,'drag_seen_ever':self.drag_seen_ever,'window_ticks':self.window_ticks,
            'milestones_paid':self.milestones_paid,'milestone_reward':self.milestone_reward})

    def restore(self,saved):
        data=copy.deepcopy(saved)
        if data['fingerprint']!=self.fingerprint:raise ValueError('Corner snapshot fingerprint mismatch')
        self.controller.validate(data['controller'])
        if any(not isinstance(data[k],bool) for k in ('require_exit','next_require_exit','drag_seen','return_drag_qualified','done',
                                                       'zone_drift_seen','drag_seen_ever')):
            raise ValueError('Invalid corner snapshot flags')
        paid=data['milestones_paid']
        if (not isinstance(paid,list) or len(set(paid))!=len(paid) or not set(paid)<=set(MILESTONES)
                or (paid and not self.milestones) or isinstance(data['window_ticks'],bool)
                or not isinstance(data['window_ticks'],int) or data['window_ticks']<0
                or not math.isclose(data['milestone_reward'],sum(MILESTONES[k] for k in paid))):
            raise ValueError('Invalid corner transition bookkeeping')
        if not isinstance(data['qualified_exits'],int) or not 0<=data['qualified_exits']<=data['controller']['completed']:
            raise ValueError('Invalid qualified exits')
        if set(data['metrics'])!=set(METRICS) or any(not math.isfinite(v) or v<0 for v in data['metrics'].values()):
            raise ValueError('Invalid corner metrics')
        if any(not math.isfinite(data[k]) for k in ('constraint_cost','line_distance','line_squared_error')):
            raise ValueError('Invalid corner counters')
        self.base.restore(data['base']);self.controller.restore(data['controller'])
        for k in ('require_exit','next_require_exit','drag_seen','return_drag_qualified','qualified_exits','constraint_cost','metrics','line_distance','line_squared_error','done','last_info',
                  'zone_drift_seen','drag_seen_ever','window_ticks','milestones_paid','milestone_reward'):
            setattr(self,k,data[k])

    def close(self):self.base.close();self.done=True
