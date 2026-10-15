"""Isolated open-loop countersteer duration skill; native forces are unchanged."""
import copy
import math

import gymnasium as gym
import numpy as np

from .native import Simulation
from .replay import frame


DURATIONS = tuple((i+1)/60 for i in range(90))
POST_RELEASE_TICKS = 30
STABLE_TICKS = 6
OBSERVATION_NAMES = ('slip_sin', 'slip_cos', 'yaw_rate', 'speed', 'nitro_remaining',
                     'drift_time', 'total_drift_time')


def require_orbit(config):
    if config.get('metadata',{}).get('kart') != 'orbit' or config['parameters'].get('kartId') != 700723:
        raise ValueError('This training task requires the original exported Orbit configuration')


def slip_angle(state):
    vx,vz=state['velocity']['x'],state['velocity']['z']
    sine,cosine=math.sin(state['heading']),math.cos(state['heading'])
    return math.atan2(vx*cosine-vz*sine,vx*sine+vz*cosine)


def duration_observation(state,turn,params):
    angle=slip_angle(state)
    return np.asarray([math.sin(-turn*angle),math.cos(angle),turn*state['yawRate']/3.,
        math.hypot(state['velocity']['x'],state['velocity']['z'])/100.,
        state['boostRemaining']/params['boostDuration'],state['driftTime']/3.,
        state['totalDriftTime']/3.],dtype=np.float32)


class CountersteerEnv(gym.Env):
    """One decision: hold opposite+I for a duration, then neutral steering/I for .5s.

    Controlled mature-drift warm starts isolate angle/yaw/speed effects on a flat
    analytic native surface. They are not reachable trajectory samples or laps.
    Nitro is already active and lasts through every candidate's entire rollout.
    The only graded objective is terminal speed. Alignment is diagnostic only.
    """
    metadata={'render_modes':[]}

    def __init__(self,config,record=False):
        super().__init__()
        self.config=copy.deepcopy(config);self.config['dt']=1/60
        self.params=self.config['parameters']
        if self.params['boostDuration'] < max(DURATIONS)+.5+1/60:
            raise ValueError('Nitro duration must cover hold and the full .5s straight')
        self.sim=Simulation(self.config)
        self.initial=self.sim.snapshot()
        self.action_space=gym.spaces.Discrete(len(DURATIONS))
        self.observation_space=gym.spaces.Box(-10.,10.,shape=(len(OBSERVATION_NAMES),),dtype=np.float32)
        self.record=record;self.frames=[];self.state=copy.deepcopy(self.initial)
        self.done=True;self.closed=False;self.turn=-1

    def reset(self,*,seed=None,options=None):
        if self.closed:raise RuntimeError('Environment is closed')
        super().reset(seed=seed);options=options or {}
        values={'angle_degrees':float(self.np_random.uniform(8,55)),
                'angular_velocity_degrees':float(self.np_random.uniform(-90,90)),
                'speed':float(self.np_random.uniform(45,80)),
                'turn':int(self.np_random.choice((-1,1)))}
        if set(options)-set(values):raise ValueError('Unknown countersteer reset option')
        values.update(options)
        if not all(isinstance(v,(int,float,np.number)) and not isinstance(v,(bool,np.bool_)) and math.isfinite(v) for v in values.values()):
            raise ValueError('Finite countersteer initial conditions required')
        angle=math.radians(values['angle_degrees']);speed=values['speed'];turn=values['turn']
        if (turn not in (-1,1) or not 0<angle<math.radians(75)
                or not self.params['exitDriftSpeed']<speed<=100 or abs(values['angular_velocity_degrees'])>180):
            raise ValueError('Invalid mature drift initial conditions')
        self.turn=int(turn)
        protected=self.params['triggerDuration']+self.params['minDriftDuration']
        state=copy.deepcopy(self.initial)
        state.update(heading=turn*angle,velocity={'x':0.,'z':float(speed)},
            yawRate=turn*math.radians(values['angular_velocity_degrees']),
            phase='released',driftTime=protected+.1,totalDriftTime=max(1.,protected+.1),
            triggerType=1.,forceSlip=True,ahead=False,previousTrigger=False,
            lastDriftSteer=float(turn),driftDirection=float(turn),returnDirection=float(turn),
            previousSteer=float(turn),previousDrift=False,returnProtectLatched=False,
            hasTriggerCuttingOper=False,previousSlipAngle=-turn*angle,
            previousSideSlip=-turn*math.sin(angle),previousVelocityRatio=abs(math.tan(angle)),
            nitroStock=0.,boostRemaining=self.params['boostDuration'],startBoostRemaining=0.)
        self.sim.restore(state);self.state=self.sim.snapshot();self.done=False
        self.conditions={k:float(v) for k,v in values.items()}
        self.frames=[]
        if self.record:self._record(0,0,False,False)
        return self._observe(),{'initial_conditions':self.conditions.copy()}

    def _observe(self):
        return np.clip(duration_observation(self.state,self.turn,self.params),-10,10)

    def _record(self,tick,steer,drift,returning):
        item=frame(self.state,{'elapsed_seconds':tick/60},[steer+1,0,int(drift),0,0])
        item.update(steer=steer,drift=drift,returning=returning,
                    slip_degrees=math.degrees(slip_angle(self.state)),yaw_degrees=math.degrees(self.state['yawRate']))
        self.frames.append(item)

    def step(self,action):
        if self.closed or self.done:raise RuntimeError('Reset before choosing another duration')
        if isinstance(action,(bool,np.bool_)) or not self.action_space.contains(action):
            raise ValueError('Choose an integer duration index')
        hold_ticks=round(DURATIONS[int(action)]*60)
        native_return_ticks=stable_ticks=0;nitro_active_all=True
        for tick in range(1,hold_ticks+POST_RELEASE_TICKS+1):
            held=tick<=hold_ticks
            command={'throttle':True,'brake':False,'steer':-self.turn if held else 0,
                     'drift':held,'boost':False,'smallBoost':False}
            nitro_active_all=nitro_active_all and self.state['boostRemaining']>0
            result=self.sim.step(command);self.state=result['state']
            native_return_ticks+=int(held and result['telemetry']['driftReturning'])
            aligned=(not held and self.state['grounded'] and self.state['phase']=='grip'
                     and abs(slip_angle(self.state))<=math.radians(3)
                     and abs(self.state['yawRate'])<=math.radians(10))
            stable_ticks=stable_ticks+1 if aligned else 0
            if self.record:self._record(tick,command['steer'],held,result['telemetry']['driftReturning'])
        speed=math.hypot(self.state['velocity']['x'],self.state['velocity']['z'])
        if not nitro_active_all:raise RuntimeError('Nitro expired during the duration trial')
        aligned=native_return_ticks>0 and stable_ticks>=STABLE_TICKS
        self.done=True
        info={'initial_conditions':self.conditions.copy(),'hold_ticks':hold_ticks,'hold_seconds':hold_ticks/60,
              'post_release_ticks':POST_RELEASE_TICKS,'elapsed_seconds':(hold_ticks+POST_RELEASE_TICKS)/60,
              'native_return_ticks':native_return_ticks,'stable_ticks':stable_ticks,'nitro_active_all':nitro_active_all,
              'final_slip_degrees':math.degrees(slip_angle(self.state)),
              'final_yaw_degrees':math.degrees(self.state['yawRate']),
              'finish_speed_kmh':speed*3.6,'is_success':True,'is_aligned':bool(aligned),
              'reason':'duration_complete'}
        # No angle/yaw/phase constraint or bonus: grade terminal speed only.
        return self._observe(),float(speed/10),True,False,info

    def close(self):
        self.closed=True;self.sim=None
