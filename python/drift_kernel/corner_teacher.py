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

CALL_LIMIT_METRES = 120.  # stop regulating a drift (and stop calling) this far past the vertex


@dataclass(frozen=True)
class TeacherParams:
    initiate_metres: float = 45.   # start steer+drift this far before the vertex
    hold_decisions: int = 6        # 20Hz decisions with drift held during initiation
    target_slip_degrees: float = 50.
    regulation: str = 'neutral'    # 'neutral' never counter-steers without I; 'opposite' does above target+6
    nitro_metres: float = -25.     # hold nitrogen from this vertex offset onwards
    call_metres: float = -8.       # earliest vertex offset for the return request
    look_metres: float = 25.
    # 'single': one drift dragged through the apex, then the frozen return.
    # 'two_drift' (human canal style): entry drift, yaw kill by opposite steer without I once the
    # remaining heading change is <= kill_degrees, into-turn steer until the drift ends naturally,
    # rapid (type 3) retrigger, short drag at drag_slip_degrees, then the frozen return.
    exit_style: str = 'single'
    kill_degrees: float = 40.
    retrigger_hold_decisions: int = 2
    drag_slip_degrees: float = 45.

    def __post_init__(self):
        if (self.regulation not in ('neutral','opposite') or self.hold_decisions<1
                or self.exit_style not in ('single','two_drift') or self.retrigger_hold_decisions<1):
            raise ValueError('Invalid teacher parameters')


class CornerTeacher:
    """Stateless: each action depends only on the current native state and wrapper flags,
    so it can also label states visited by another policy (DAgger)."""
    def __init__(self,params=TeacherParams()):
        self.params=params

    def reset(self):pass

    def _follow(self,env,state):
        p=env.base.projection;q=env.course.sample(p.s+self.params.look_metres)
        desired=math.atan2(q.x-state['position']['x'],q.z-state['position']['z'])
        error=(desired-state['heading']+math.pi)%(2*math.pi)-math.pi-.15*state['yawRate']
        return 1 if error>.03 else -1 if error<-.03 else 0

    def act(self,env):
        """Return [steer+1, brake, drift, nitrogen, small_boost] for the current decision."""
        state=env.state;params=self.params;control=env.controller
        target,corner_turn=env.course.right_angle_corners[env.last_info['target_corner_index']]
        turn=1 if corner_turn>0 else -1
        offset=(env.base.projection.s-target+env.course.length/2)%env.course.length-env.course.length/2
        if params.exit_style=='two_drift':return self._two_drift(env,state,target,turn,offset)
        steer=self._follow(env,state);drift=0
        hold_seconds=3*params.hold_decisions/60
        if control.active or control.calls:
            pass
        elif state['phase']=='grip':
            if -params.initiate_metres<=offset<0:steer=turn;drift=1
        elif state['phase'] in ('trigger','held') and state['driftTime']<hold_seconds-1e-9:
            steer=turn;drift=1
        elif -params.initiate_metres<=offset<=CALL_LIMIT_METRES:
            angle=-turn*math.degrees(slip_angle(state))
            steer=turn if angle<params.target_slip_degrees else (
                -turn if params.regulation=='opposite' and angle>=params.target_slip_degrees+6 else 0)
            if control.available_ticks(state) and env.drag_seen and offset>=params.call_metres:
                steer=-turn;drift=1
        return [steer+1,0,drift,int(offset>=params.nitro_metres),1]

    def _two_drift(self,env,state,target,turn,offset):
        params=self.params;control=env.controller
        steer=self._follow(env,state);drift=0
        second=state['triggerType'] in (3,4)
        exit_heading=env.course.sample(target+60).heading
        remaining=turn*math.degrees((exit_heading-state['heading']+math.pi)%(2*math.pi)-math.pi)
        angle=-turn*math.degrees(slip_angle(state))
        hold=params.retrigger_hold_decisions if second else params.hold_decisions
        if control.active or control.calls:
            pass
        elif state['phase']=='grip':
            if -params.initiate_metres<=offset<0:steer=turn;drift=1
            elif (-15<=offset<=CALL_LIMIT_METRES and state['timeSinceDriftEnd']<.45
                  and not state['lastDriftWasBroken']):steer=turn;drift=1
        elif state['phase'] in ('trigger','held') and state['driftTime']<3*hold/60-1e-9:
            steer=turn;drift=1
        elif not second and remaining<=params.kill_degrees:
            steer=-turn if turn*state['yawRate']>0 else turn
        elif -params.initiate_metres<=offset<=CALL_LIMIT_METRES:
            steer=turn if angle<(params.drag_slip_degrees if second else params.target_slip_degrees) else 0
            if second and control.available_ticks(state):steer=-turn;drift=1
        return [steer+1,0,drift,int(offset>=params.nitro_metres),1]


def run_episode(env,teacher,seed,corner_index,randomize=True,observations=None,actions=None,options=None):
    obs,info=env.reset(seed=seed,options=options or {'randomize':randomize,'corner_index':corner_index});teacher.reset()
    done=False;rewards=[]
    while not done:
        action=teacher.act(env)
        if observations is not None:observations.append(obs);actions.append(action)
        obs,reward,term,trunc,info=env.step(action);rewards.append(reward);done=term or trunc
    return info,rewards


def main():
    from .config import load_config
    from .corner_env import OBJECTIVES, FrozenCornerEnv, race_aggregate
    from .frozen_countersteer import FrozenCountersteer
    from .replay import save_replay
    from .study import aggregate_trials
    from .track import CornerTrack
    from .train_corner import reset_options, track_identity
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--skill',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--start-seed',type=int,required=True)
    p.add_argument('--episodes',type=int,default=32);p.add_argument('--params',type=json.loads,default={})
    p.add_argument('--objective',choices=OBJECTIVES,default='countersteer_exit')
    p.add_argument('--track',type=Path,help='Local corner-track bundle; episodes cycle through its validation entries')
    args=p.parse_args()
    config=load_config(args.config);skill=FrozenCountersteer.load(args.skill,config);params=TeacherParams(**args.params)
    track=CornerTrack.load(args.track) if args.track else None
    env=FrozenCornerEnv(config,skill,record=True,diagnostics=True,objective=args.objective,track=track);teacher=CornerTeacher(params);rows=[];frames=[]
    try:
        for i,seed in enumerate(range(args.start_seed,args.start_seed+args.episodes)):
            info,_=run_episode(env,teacher,seed,i%2,options=reset_options(track,i))
            rows.append({'seed':seed,**info,'call_states':[{'hold_ticks':s['hold_ticks']} for s in env.controller.starts]})
            if i==0:frames=env.frames.copy()
        report={'controller':'scripted reference driver (not PPO)','params':asdict(params),'skill_fingerprint':skill.fingerprint,
                'objective':args.objective,'track':track_identity(track),'seeds':[args.start_seed,args.start_seed+args.episodes-1],
                'aggregate':{**aggregate_trials(rows,20.),**race_aggregate(rows)},'trials':rows}
        args.output.mkdir(parents=True,exist_ok=True);(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        save_replay(args.output/'replay.html',env.course,frames,{'stage':'right_angle','evaluation':report['aggregate']},collider=config['collider'])
        print(json.dumps(report['aggregate'],indent=2))
    finally:env.close()


if __name__=='__main__':main()
