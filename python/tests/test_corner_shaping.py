import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_corner_skill import fixture
from test_corner_track import write_bundle

ACTIONS=[[0 if 10<=i<20 else 1,0,int(10<=i<14),1,0] for i in range(80)]


class ShapingPhaseOutTests(unittest.TestCase):
    def make_env(self,**kwargs):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();env=FrozenCornerEnv(config,skill,**kwargs);self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False});return env

    def test_objective_and_shaping_terms_partition_every_native_reward_term(self):
        from drift_kernel.corner_env import OBJECTIVE_REWARD_KEYS,SHAPING_REWARD_KEYS
        from drift_kernel.rewards import REWARD_KEYS
        self.assertEqual(set(OBJECTIVE_REWARD_KEYS)|set(SHAPING_REWARD_KEYS),set(REWARD_KEYS))
        self.assertFalse(set(OBJECTIVE_REWARD_KEYS)&set(SHAPING_REWARD_KEYS))
        self.assertEqual(set(OBJECTIVE_REWARD_KEYS),{'time','finish','failure'})

    def test_weight_scales_shaping_linearly_without_changing_physics(self):
        envs=[self.make_env(objective='race',shaping_weight=w,milestones=True) for w in (1.,.5,0.)]
        returns=[0.,0.,0.]
        for action in ACTIONS:
            steps=[env.step(action) for env in envs]
            for k in (1,2):
                np.testing.assert_array_equal(steps[0][0],steps[k][0]);self.assertEqual(envs[0].state,envs[k].state)
            self.assertAlmostEqual(steps[1][1],(steps[0][1]+steps[2][1])/2,places=9)
            for k in range(3):returns[k]+=steps[k][1]
            if steps[0][2] or steps[0][3]:break
        totals=steps[0][4]['reward_totals']
        self.assertEqual(totals,steps[2][4]['reward_totals'],'raw terms stay as metrics at every weight')
        self.assertAlmostEqual(returns[0],sum(totals.values()),places=6)
        self.assertAlmostEqual(returns[2],sum(totals[k] for k in ('time','finish','failure','exit_value','exit_constraint')),places=6)
        self.assertEqual([s[4]['shaping_weight'] for s in steps],[1.,.5,0.])

    def test_time_only_reward_ignores_every_shaping_term(self):
        env=self.make_env(objective='race',shaping_weight=0.,milestones=True)
        components={k:0. for k in env.base.reward_components};components.update(progress=5.,no_nitro=-3.,corner_gather=2.,collision=-1.)
        self.assertEqual(env._weighted(components),0.)
        components['time']=-.05;self.assertAlmostEqual(env._weighted(components),-.05)
        self.assertEqual(env._milestone('zone_drift'),0.);self.assertEqual(env.milestone_reward,1.)

    def test_invalid_weights_are_rejected_and_weights_change_identity(self):
        from drift_kernel.train_corner import task_name
        for weight in (-.1,1.5,math.nan,True,'1'):
            with self.assertRaises(ValueError):self.make_env(shaping_weight=weight)
        a=self.make_env(objective='race');b=self.make_env(objective='race',shaping_weight=.5)
        self.assertNotEqual(a.fingerprint,b.fingerprint)
        self.assertNotEqual(task_name('race',None,1.),task_name('race',None,.5))
        self.assertEqual(task_name('race',None,0),task_name('race',None,0.))

    def test_checkpoints_carry_their_weight_and_old_metadata_cannot_load(self):
        from stable_baselines3 import PPO
        from drift_kernel.corner_env import FrozenCornerEnv
        from drift_kernel.train_corner import checkpoint_metadata,load_corner_policy
        config,skill=fixture();env=FrozenCornerEnv(config,skill,objective='race',shaping_weight=.5);self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,seed=42)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'actor.zip';model.save(path)
            metadata=checkpoint_metadata(config,skill,env.observation_names,42,objective='race',shaping_weight=.5)
            path.with_suffix('.json').write_text(json.dumps(metadata))
            _,loaded=load_corner_policy(path,config,skill);self.assertEqual(loaded['shaping_weight'],.5)
            for forged in ({k:v for k,v in metadata.items() if k!='shaping_weight'},{**metadata,'shaping_weight':1.}):
                path.with_suffix('.json').write_text(json.dumps(forged))
                with self.assertRaises(ValueError):load_corner_policy(path,config,skill)

    def test_critic_refit_changes_only_the_value_network(self):
        from stable_baselines3 import PPO
        from drift_kernel.corner_env import FrozenCornerEnv
        from drift_kernel.train_corner import critic_refit
        config,skill=fixture();env=FrozenCornerEnv(config,skill,objective='race');self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,seed=3,policy_kwargs={'net_arch':{'pi':[16],'vf':[16]}})
        policy=model.policy
        critic={id(p) for p in (*policy.mlp_extractor.value_net.parameters(),*policy.value_net.parameters())}
        before={name:p.detach().clone() for name,p in policy.named_parameters()}
        result=critic_refit(model,config,skill,None,2,5,20,'gather',False,.995,'race',0.)
        changed={name for name,p in policy.named_parameters() if not np.array_equal(before[name].numpy(),p.detach().numpy())}
        self.assertTrue(changed);self.assertTrue(all(id(dict(policy.named_parameters())[n]) in critic for n in changed))
        self.assertLess(result['value_mse_after'],result['value_mse_before'])
        self.assertEqual((result['seeds'],result['episodes'],result['shaping_weight']),([5,6],2,0.))

    def test_resume_only_continues_the_same_weight_or_one_explicit_lower_step(self):
        from drift_kernel.train_corner import check_resume_reward
        meta={'reward_preset':'gather','milestones':False,'objective':'race','shaping_weight':.5}
        check_resume_reward(meta,'gather',False,'race',.5,False)
        check_resume_reward(meta,'gather',False,'race',0.,True)
        for weight,step in ((0.,False),(1.,False),(.5,True),(1.,True)):
            with self.assertRaises(ValueError):check_resume_reward(meta,'gather',False,'race',weight,step)
        with self.assertRaises(ValueError):check_resume_reward(meta,'dense',False,'race',.5,False)


class EntrySplitTests(unittest.TestCase):
    def test_selection_and_report_halves_partition_validation(self):
        from drift_kernel.track import CornerTrack
        from drift_kernel.train_corner import entry_subset,reset_options
        with tempfile.TemporaryDirectory() as folder:
            track=CornerTrack.load(write_bundle(folder,('train',)+('validation',)*5))
        select,report=entry_subset(track,'select'),entry_subset(track,'report')
        self.assertEqual((select,report),((1,3,5),(2,4)))
        self.assertEqual(entry_subset(track,'validation'),(1,2,3,4,5));self.assertEqual(entry_subset(track,'train'),(0,))
        self.assertEqual([reset_options(track,i,'report')['entry_index'] for i in range(4)],[2,4,2,4])
        self.assertEqual(reset_options(track,1)['entry_index'],2)
        with self.assertRaises(ValueError):entry_subset(track,'test')
        with tempfile.TemporaryDirectory() as folder:
            single=CornerTrack.load(write_bundle(folder,('train','validation')))
        with self.assertRaises(ValueError):entry_subset(single,'report')


class LineMetricTests(unittest.TestCase):
    def test_metrics_count_native_drift_and_nitro_and_survive_snapshots(self):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();env=FrozenCornerEnv(config,skill,diagnostics=True,objective='race');self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False})
        for action in ACTIONS[:30]:info=env.step(action)[4]
        self.assertGreaterEqual(info['drift_starts'],1);self.assertLessEqual(info['drift_ends'],info['drift_starts'])
        self.assertTrue(0<=info['nitro_coverage']<=1);self.assertEqual(info['nitro_wasted_bottles'],0)
        self.assertTrue(math.isfinite(info['max_overshoot_degrees']));self.assertGreater(info['min_speed_kmh'],0)
        saved=env.snapshot();before=env.line_metrics.summary()
        for action in ACTIONS[30:40]:env.step(action)
        env.restore(saved);self.assertEqual(env.line_metrics.summary(),before)
        forged=copy.deepcopy(saved);forged['line_metrics']['active_ticks']=forged['line_metrics']['ticks']+1
        with self.assertRaises(ValueError):env.restore(forged)
        forged=copy.deepcopy(saved);forged['line_metrics']=None
        with self.assertRaises(ValueError):env.restore(forged)
        self.assertEqual(env.line_metrics.summary(),before,'failed restores are atomic')

    def test_training_env_skips_metrics(self):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();env=FrozenCornerEnv(config,skill,objective='race');self.addCleanup(env.close)
        _,info=env.reset(seed=0,options={'randomize':False})
        self.assertIsNone(env.line_metrics);self.assertNotIn('nitro_coverage',info)


class HumanWarmstartTests(unittest.TestCase):
    def setUp(self):
        from drift_kernel.track import CornerTrack
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        path=write_bundle(self.folder.name,('train','validation'));bundle=json.loads(path.read_text())
        bundle['entries'][1]['source_tick']=100000;path.write_text(json.dumps(bundle))
        self.track=CornerTrack.load(path);self.config,self.skill=fixture()

    def record(self,limit=None):
        """A replay whose per-tick inputs are a scripted driver's 20Hz decisions from the training entry."""
        from drift_kernel.corner_env import CORNER_TIMEOUT_SECONDS, FrozenCornerEnv
        from drift_kernel.corner_teacher import CornerTeacher,TeacherParams
        env=FrozenCornerEnv(self.config,self.skill,objective='race',track=self.track);self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False,'entry_index':0});teacher=CornerTeacher(TeacherParams(exit_style='two_drift'))
        actions=[];done=False
        while not done:
            action=teacher.act(env);actions.append(action);_,_,term,trunc,info=env.step(action);done=term or trunc
        inputs=[{'tick':1+3*k,'input':{'steer':a[0]-1,'brake':bool(a[1]),'drift':bool(a[2]),'boost':bool(a[3]),'smallBoost':bool(a[4])}}
                for k,a in enumerate(actions)]
        path=Path(self.folder.name)/'replay.json'
        # A perturbed start can run longer than the recorded fixed finish.
        # Keep the synthetic record available through the full episode budget.
        duration=limit if limit is not None else max(3*len(actions)+60,round(CORNER_TIMEOUT_SECONDS*60)+3)
        path.write_text(json.dumps({'actors':[{'inputs':inputs,'durationTicks':duration}]}))
        return path,actions,info

    def test_fixed_rollout_reproduces_the_recording_and_labels_its_requests(self):
        from drift_kernel import human_demo
        from drift_kernel.corner_env import FrozenCornerEnv
        path,actions,info=self.record();ticks,digest=human_demo.load_replay(path)
        self.assertEqual(len(digest),64);self.assertEqual(ticks[0],None)
        env=FrozenCornerEnv(self.config,self.skill,objective='race',track=self.track);self.addCleanup(env.close)
        data={'x':[],'y':[],'returns':[]}
        episodes=human_demo.collect(env,self.track,ticks,1,7,.995,data)
        self.assertEqual([(e['entry_index'],e['seed'],e['perturbed']) for e in episodes],[(0,7,False),(0,8,True)])
        fixed=episodes[0];self.assertTrue(info['is_success']);self.assertTrue(fixed['is_success'])
        self.assertEqual(fixed['equivalent_seconds'],info['equivalent_seconds']);self.assertEqual(fixed['decisions'],len(actions))
        labels=iter(map(list,actions))
        self.assertTrue(all(any(y==a for a in labels) for y in data['y'][:fixed['labelled']]),'labels are the recorded requests, in order')
        self.assertEqual(fixed['labelled']+fixed['skill_owned'],len(actions),'decisions owned by the frozen skill are not labelled')
        self.assertEqual(fixed['skill_owned']>0,fixed['countersteer_calls']>0)
        self.assertEqual(len(data['x']),len(data['returns']))

    def test_replay_window_may_not_reach_validation_laps(self):
        from drift_kernel import human_demo
        from drift_kernel.corner_env import FrozenCornerEnv
        path,_,_=self.record();ticks,_=human_demo.load_replay(path)
        bundle=json.loads((Path(self.folder.name)/'track.json').read_text());bundle['entries'][1]['source_tick']=30
        (Path(self.folder.name)/'track.json').write_text(json.dumps(bundle))
        from drift_kernel.track import CornerTrack
        near=CornerTrack.load(Path(self.folder.name)/'track.json')
        env=FrozenCornerEnv(self.config,self.skill,objective='race',track=near);self.addCleanup(env.close)
        with self.assertRaisesRegex(ValueError,'validation'):human_demo.collect(env,near,ticks,0,0,.995,{'x':[],'y':[],'returns':[]})

    def test_warmstart_fits_the_actor_and_records_provenance(self):
        from stable_baselines3 import PPO
        from drift_kernel.corner_env import FrozenCornerEnv
        from drift_kernel.train_corner import human_warmstart
        path,_,_=self.record()
        env=FrozenCornerEnv(self.config,self.skill,objective='race',track=self.track);self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,seed=1)
        before=[p.detach().clone() for p in model.policy.parameters()]
        result=human_warmstart(model,self.config,self.skill,self.track,path,0,11,1,'gather',False,.995,'race',0.)
        self.assertEqual((result['dagger_rounds'],result['entries'],result['episodes'],result['seeds']),(0,'train',1,[11,11]))
        self.assertIn('user replay',result['controller']);self.assertGreater(result['decisions'],0)
        self.assertTrue(any(not np.array_equal(a.numpy(),b.detach().numpy()) for a,b in zip(before,model.policy.parameters())))


if __name__=='__main__':unittest.main()
