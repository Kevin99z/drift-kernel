"""Immutable actor inference; whole-corner PPO never optimizes these weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from . import countersteer_v2 as v2
from .countersteer import DURATIONS, OBSERVATION_NAMES, duration_observation, require_orbit
from .env import configuration_hash
from .native_identity import REFACTORED_SOURCES, recorded

NATIVE_SOURCES=('include/driftkernel/kernel.hpp','src/kernel.cpp','src/dynamics.cpp','src/boost.cpp',
                'src/contact.cpp','bindings/python/module.cpp','python/drift_kernel/countersteer.py')+REFACTORED_SOURCES
# v1 availability as originally enforced by the corner wrapper; v2 manifests record their own.
V1_AVAILABILITY={'slip_degrees':[8.,55.],'speed_mps':[45.,80.],'relative_yaw_degrees':[-90.,90.]}


def native_fingerprint(extra=()):
    root=Path(__file__).resolve().parents[2]
    digest=hashlib.sha256()
    for name in NATIVE_SOURCES+tuple(extra):
        digest.update(name.encode());digest.update((root/name).read_bytes())
    return recorded(digest.hexdigest())


def native_fingerprint_v2():
    return native_fingerprint(('python/drift_kernel/countersteer_v2.py',))


def write_actor(arrays,destination,manifest):
    """Write a frozen tanh MLP; the manifest gains the actor checksum. Never overwrites."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    path=destination/'actor.npz';np.savez_compressed(path,**{k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()})
    manifest={**manifest,'actor_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def export_actor(model,config,destination,provenance):
    import torch
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    model.policy.set_training_mode(False)
    layers=list(model.policy.mlp_extractor.policy_net)+[model.policy.action_net]
    arrays={};linear=0
    for index,layer in enumerate(layers):
        if isinstance(layer,torch.nn.Linear):
            arrays[f'w{linear}']=layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f'b{linear}']=layer.bias.detach().cpu().numpy().astype(np.float32);linear+=1
        elif not isinstance(layer,torch.nn.Tanh):
            raise ValueError('Frozen duration actor supports only Linear/Tanh networks')
    if linear!=3 or arrays['w0'].shape[1]!=len(OBSERVATION_NAMES) or arrays['w2'].shape[0]!=len(DURATIONS):
        raise ValueError('Unexpected duration actor architecture')
    path=destination/'actor.npz';np.savez_compressed(path,**arrays)
    manifest={'schema':1,'skill':'orbit-countersteer-v1','actor_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'native_fingerprint':native_fingerprint(),'config_hash':configuration_hash({**config,'dt':1/60}),
              'observations':list(OBSERVATION_NAMES),'durations_ticks':list(range(1,91)),
              'post_release_ticks':30,'physics_hz':60,'activation':'tanh','dtype':'float32',
              'provenance':provenance,'objective':'Maximum native speed .5s after simultaneous steering/drift release under nitro.'}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


class FrozenCountersteer:
    """schema 1: orbit-countersteer-v1 (unchanged checks). schema 2: countersteer_v2 straightening skill."""
    def __init__(self,manifest,arrays):
        self.manifest=manifest
        self.arrays={k:np.array(v,copy=True) for k,v in arrays.items()}
        for value in self.arrays.values():value.setflags(write=False)
        self.fingerprint=manifest['actor_sha256']
        self.version=manifest.get('schema',1)
        self.observation_names=tuple(manifest.get('observations',OBSERVATION_NAMES))
        self.max_hold_ticks=len(manifest.get('durations_ticks',DURATIONS));self.neutral_ticks=manifest.get('post_release_ticks',30)
        # v1 assumed nitro lasting through the whole trial; v2 trained with nitro on or off.
        self.requires_nitro=self.version==1
        self.availability=manifest['availability'] if self.version==2 else V1_AVAILABILITY

    @classmethod
    def load(cls,path,config):
        path=Path(path);manifest=json.loads((path/'manifest.json').read_text());data=(path/'actor.npz').read_bytes()
        if hashlib.sha256(data).hexdigest()!=manifest['actor_sha256']:raise ValueError('Frozen actor checksum mismatch')
        if manifest['config_hash']!=configuration_hash({**config,'dt':1/60}):raise ValueError('Frozen actor configuration mismatch')
        if manifest.get('schema')==2:
            names,durations=v2.OBSERVATION_NAMES,list(v2.DURATIONS_TICKS)
            availability=manifest.get('availability')
            if (manifest['native_fingerprint']!=native_fingerprint_v2() or manifest['observations']!=list(names)
                    or manifest['durations_ticks']!=durations or manifest['post_release_ticks']!=v2.NEUTRAL_TICKS
                    or manifest.get('score_ticks')!=v2.SCORE_TICKS
                    or manifest['physics_hz']!=60 or manifest['activation']!='tanh' or manifest['dtype']!='float32'
                    or not isinstance(availability,dict) or set(availability)!=set(V1_AVAILABILITY)
                    or any(len(v)!=2 or not v[0]<v[1] for v in availability.values())):
                raise ValueError('Frozen actor native code or schema mismatch')
        elif (manifest['schema']!=1 or manifest['native_fingerprint']!=native_fingerprint()
                or manifest['observations']!=list(OBSERVATION_NAMES) or manifest['durations_ticks']!=list(range(1,91))
                or manifest['post_release_ticks']!=30 or manifest['physics_hz']!=60
                or manifest['activation']!='tanh' or manifest['dtype']!='float32'):
            raise ValueError('Frozen actor native code or schema mismatch')
        else:names,durations=OBSERVATION_NAMES,DURATIONS
        with np.load(path/'actor.npz',allow_pickle=False) as archive:arrays=dict(archive)
        if set(arrays)!={f'{kind}{i}' for i in range(3) for kind in ('w','b')}:
            raise ValueError('Invalid frozen actor arrays')
        widths=[len(names)]
        for i in range(3):
            w,b=arrays[f'w{i}'],arrays[f'b{i}']
            if w.dtype!=np.float32 or b.dtype!=np.float32 or w.ndim!=2 or b.shape!=(w.shape[0],) or w.shape[1]!=widths[-1] or not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
                raise ValueError('Invalid frozen actor layer')
            widths.append(w.shape[0])
        if widths[-1]!=len(durations):raise ValueError('Invalid frozen actor output')
        return cls(manifest,arrays)

    def action(self,observation):
        x=np.asarray(observation,dtype=np.float32)
        if x.shape!=(len(self.observation_names),) or not np.all(np.isfinite(x)):raise ValueError('Invalid duration observation')
        x=np.clip(x,-10,10)
        for i in range(3):
            x=self.arrays[f'w{i}']@x+self.arrays[f'b{i}']
            if i<2:x=np.tanh(x)
        return int(np.argmax(x))

    def observe(self,state,turn,params):
        return v2.observation(state,turn,params) if self.version==2 else duration_observation(state,turn,params)

    def ticks(self,state,turn,params):
        if turn not in (-1,1):raise ValueError('Invalid drift direction')
        return self.action(self.observe(state,turn,params))+1


def main():
    from .config import load_config
    from .train_countersteer import load_duration_policy
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    config=load_config(args.config);require_orbit(config)
    model=load_duration_policy(args.checkpoint,config)
    source=json.loads(args.checkpoint.with_suffix('.json').read_text())
    manifest=export_actor(model,config,args.output,{'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                         'source_manifest':source,'selection':'Training seed42 chosen using original validation speed only.'})
    shutil.copy2(args.checkpoint,args.output/'source-checkpoint.zip')
    print(json.dumps({'output':str(args.output),'actor_sha256':manifest['actor_sha256'],'frozen':True}))


if __name__=='__main__':main()
