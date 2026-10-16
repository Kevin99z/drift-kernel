import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch

from test_corner_skill import fixture


class CornerTrainingTests(unittest.TestCase):
    def test_resume_keeps_the_faster_existing_incumbent(self):
        from drift_kernel.train_corner import CornerCallback
        config,skill=fixture()
        class Model:
            num_timesteps=100
            def save(self,path):Path(path).write_bytes(b'checkpoint')
        with tempfile.TemporaryDirectory() as folder:
            callback=CornerCallback(config,skill,Path(folder),42,100,41000,2,())
            callback.model=Model()
            with patch('drift_kernel.train_corner.evaluate',return_value=({'aggregate':{'mean_capped_seconds':5.,'episodes':2}},[],None)):
                callback.validate()
            incumbent=(Path(folder)/'best.json').read_text()
            resumed=CornerCallback(config,skill,Path(folder),42,100,41000,2,())
            resumed.model=Model()
            with patch('drift_kernel.train_corner.evaluate',return_value=({'aggregate':{'mean_capped_seconds':8.,'episodes':2}},[],None)):
                resumed.validate()
            self.assertEqual(resumed.best,5.)
            self.assertEqual((Path(folder)/'best.json').read_text(),incumbent)

    def test_checkpoint_reloads_and_rejects_a_different_skill(self):
        from stable_baselines3 import PPO
        from drift_kernel.corner_env import FrozenCornerEnv
        from drift_kernel.train_corner import checkpoint_metadata,load_corner_policy
        config,skill=fixture();env=FrozenCornerEnv(config,skill);self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,seed=42)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'actor.zip';model.save(path)
            path.with_suffix('.json').write_text(json.dumps(checkpoint_metadata(config,skill,env.observation_names,42)))
            loaded,_=load_corner_policy(path,config,skill);obs,_=env.reset(seed=42)
            np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],loaded.predict(obs,deterministic=True)[0])
            skill.fingerprint='another actor'
            with self.assertRaises(ValueError):load_corner_policy(path,config,skill)

    def test_training_can_defer_observations_and_diagnostics_without_changing_physics(self):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();fast=FrozenCornerEnv(config,skill);measured=FrozenCornerEnv(config,skill,diagnostics=True)
        self.addCleanup(fast.close);self.addCleanup(measured.close)
        a,_=fast.reset(seed=42);b,_=measured.reset(seed=42);np.testing.assert_array_equal(a,b)
        for _ in range(20):
            x=fast.step([1,0,0,1,0]);y=measured.step([1,0,0,1,0])
            np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[1:4],y[1:4]);self.assertEqual(fast.state,measured.state)
            if x[2] or x[3]:break
