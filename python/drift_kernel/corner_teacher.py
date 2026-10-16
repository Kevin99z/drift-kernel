"""Scripted right-angle reference driver; a labelled baseline/teacher, never a PPO result.

It issues the same five 20Hz controls as the driving actor through FrozenCornerEnv,
so the frozen return actor, eligibility checks and native physics are unchanged.
Every decision uses quantities the actor also observes: route geometry, native
slip/yaw/phase, the countersteer availability flag and the apex-drag flag.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from .countersteer import slip_angle


@dataclass(frozen=True)
class TeacherParams:
    initiate_metres: float = 45.   # start steer+drift this far before the vertex
    hold_decisions: int = 6        # 20Hz decisions with drift held during initiation
    target_slip_degrees: float = 50.
    regulation: str = 'neutral'    # 'neutral' never counter-steers without I; 'opposite' does above target+6
    nitro_metres: float = -25.     # hold nitrogen from this vertex offset onwards
    call_metres: float = -8.       # earliest vertex offset for the return request
    look_metres: float = 25.

    def __post_init__(self):
        if self.regulation not in ('neutral','opposite') or self.hold_decisions<1:
            raise ValueError('Invalid teacher parameters')


class CornerTeacher:
    def __init__(self,params=TeacherParams()):
        self.params=params;self.reset()

    def reset(self):
        self.phase='approach';self.held=0

    def _follow(self,env,state):
        p=env.base.projection;q=env.course.sample(p.s+self.params.look_metres)
        desired=math.atan2(q.x-state['position']['x'],q.z-state['position']['z'])
        error=(desired-state['heading']+math.pi)%(2*math.pi)-math.pi-.15*state['yawRate']
        return 1 if error>.03 else -1 if error<-.03 else 0

    def act(self,env):
        """Return [steer+1, brake, drift, nitrogen, small_boost] for the current decision."""
        state=env.state;params=self.params
        target,corner_turn=env.course.right_angle_corners[env.last_info['target_corner_index']]
        turn=1 if corner_turn>0 else -1
        offset=(env.base.projection.s-target+env.course.length/2)%env.course.length-env.course.length/2
        steer=self._follow(env,state);drift=0
        if self.phase=='approach' and offset>=-params.initiate_metres:self.phase='initiate'
        if self.phase=='initiate':
            steer=turn;drift=1;self.held+=1
            if self.held>=params.hold_decisions:self.phase='sustain'
        elif self.phase=='sustain':
            if state['phase']=='grip' and not env.controller.active:
                self.phase='lost'
            else:
                angle=-turn*math.degrees(slip_angle(state))
                steer=turn if angle<params.target_slip_degrees else (
                    -turn if params.regulation=='opposite' and angle>=params.target_slip_degrees+6 else 0)
                if env.controller.available_ticks(state) and env.drag_seen and offset>=params.call_metres:
                    steer=-turn;drift=1;self.phase='called'
        return [steer+1,0,drift,int(offset>=params.nitro_metres),1]


def run_episode(env,teacher,seed,corner_index,randomize=True,observations=None,actions=None):
    obs,info=env.reset(seed=seed,options={'randomize':randomize,'corner_index':corner_index});teacher.reset()
    done=False;rewards=[]
    while not done:
        action=teacher.act(env)
        if observations is not None:observations.append(obs);actions.append(action)
        obs,reward,term,trunc,info=env.step(action);rewards.append(reward);done=term or trunc
    return info,rewards


def main():
    from .config import load_config
    from .corner_env import FrozenCornerEnv
    from .frozen_countersteer import FrozenCountersteer
    from .replay import save_replay
    from .study import aggregate_trials
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--skill',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--start-seed',type=int,required=True)
    p.add_argument('--episodes',type=int,default=32);p.add_argument('--params',type=json.loads,default={})
    args=p.parse_args()
    config=load_config(args.config);skill=FrozenCountersteer.load(args.skill,config);params=TeacherParams(**args.params)
    env=FrozenCornerEnv(config,skill,record=True,diagnostics=True);teacher=CornerTeacher(params);rows=[];frames=[]
    try:
        for i,seed in enumerate(range(args.start_seed,args.start_seed+args.episodes)):
            info,_=run_episode(env,teacher,seed,i%2)
            rows.append({'seed':seed,**info,'call_states':[{'hold_ticks':s['hold_ticks']} for s in env.controller.starts]})
            if i==0:frames=env.frames.copy()
        report={'controller':'scripted reference driver (not PPO)','params':asdict(params),'skill_fingerprint':skill.fingerprint,
                'seeds':[args.start_seed,args.start_seed+args.episodes-1],'aggregate':aggregate_trials(rows,20.),'trials':rows}
        args.output.mkdir(parents=True,exist_ok=True);(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        save_replay(args.output/'replay.html',env.course,frames,{'stage':'right_angle','evaluation':report['aggregate']},collider=config['collider'])
        print(json.dumps(report['aggregate'],indent=2))
    finally:env.close()


if __name__=='__main__':main()
