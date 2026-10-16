import tempfile
import unittest
from pathlib import Path
import numpy as np


class FrozenCountersteerTests(unittest.TestCase):
    def test_exported_actor_matches_torch_and_detects_modified_weights(self):
        from stable_baselines3 import PPO
        from drift_kernel.countersteer import CountersteerEnv
        from drift_kernel.config import synthetic_config
        from drift_kernel.frozen_countersteer import export_actor, FrozenCountersteer
        config=synthetic_config();config['parameters']['boostDuration']=3.
        env=CountersteerEnv(config);self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,seed=42,device='cpu',n_steps=8,batch_size=8)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'skill';export_actor(model,config,path,{'fixture':'authored synthetic test'})
            frozen=FrozenCountersteer.load(path,config)
            for seed in range(100):
                obs,_=env.reset(seed=seed)
                self.assertEqual(frozen.action(obs),int(model.predict(obs,deterministic=True)[0]))
            with self.assertRaises(FileExistsError):export_actor(model,config,path,{})
            data=path/'actor.npz';data.write_bytes(data.read_bytes()+b'modified')
            with self.assertRaisesRegex(ValueError,'checksum'):FrozenCountersteer.load(path,config)

    def test_loading_rejects_another_vehicle_configuration(self):
        from stable_baselines3 import PPO
        from drift_kernel.countersteer import CountersteerEnv
        from drift_kernel.config import synthetic_config
        from drift_kernel.frozen_countersteer import export_actor, FrozenCountersteer
        config=synthetic_config();config['parameters']['boostDuration']=3.
        env=CountersteerEnv(config);self.addCleanup(env.close)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'skill';export_actor(PPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8),config,path,{})
            config['parameters']['driveForce']+=1
            with self.assertRaisesRegex(ValueError,'configuration'):FrozenCountersteer.load(path,config)
