"""Direct controls for batched right-angle corners. Each action spans three 60 Hz ticks."""
from __future__ import annotations

import copy
import math

import gymnasium as gym
from gymnasium.utils import seeding
import numpy as np

from .course import Course
from .env import STAGES
from .native import Simulation, load_extension
from .rewards import REWARD_PRESETS

OBJECTIVES = ("segment", "race")


def validate_shaping_weight(weight):
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Shaping weight must be a finite number in [0, 1]")
    return float(weight)


PRECISIONS = {'float64': '_batch', 'float32': '_batch_f32'}


def course_arrays(course):
    """Exact NumPy inputs of Course.project/sample/contains/distance_to_edges."""
    def ring(polygon):
        edges = np.roll(polygon, -1, axis=0) - polygon
        return edges, np.sum(edges * edges, axis=1)
    inner_edges, inner_sq = ring(course.inner)
    outer_edges, outer_sq = ring(course.outer)
    corners = course.right_angle_corners
    return {'center': course.centerline, 'inner': course.inner, 'outer': course.outer, 's': course._s, 'edges': course._edges,
            'lengths': course._lengths, 'inner_edges': inner_edges, 'inner_edge_sq': inner_sq, 'outer_edges': outer_edges,
            'outer_edge_sq': outer_sq, 'gate_s': course.gate_s, 'corner_s': np.array([s for s, _ in corners]),
            'corner_turn': np.array([t for _, t in corners]), 'length': course.length, 'half_width': course.half_width}


def entry_states(track, initial):
    """DriftEnv._restore_entry before randomization: recorded fields overlaid on the initial native state."""
    states = []
    for entry in track.entries:
        state = copy.deepcopy(initial)
        state.pop('groundContact', None)
        state.update({k: copy.deepcopy(v) for k, v in entry['state'].items() if k in state})
        state['position'] = {**initial['position'], **{k: v for k, v in entry['state']['position'].items() if k in initial['position']}}
        states.append(state)
    return states


def environment_options(config, track, reward_preset, milestones, objective, shaping_weight):
    """Shared construction inputs of every backend (CPU double/float, CUDA)."""
    if objective not in OBJECTIVES or reward_preset not in REWARD_PRESETS:
        raise ValueError('Unknown objective or reward preset')
    config = copy.deepcopy(config); config['dt'] = 1 / 60
    course = track.course if track is not None else Course.canal_rectangle()
    initial = Simulation(config, course.triangles, course.layers, legacy=True).snapshot()
    options = {'preset': REWARD_PRESETS.index(reward_preset), 'objective': OBJECTIVES.index(objective), 'milestones': bool(milestones),
               'shaping_weight': validate_shaping_weight(shaping_weight),
               'exit_metres': float(track.exit_metres if track is not None else STAGES['right_angle']['exit_distance']),
               'collider_half_x': config['collider']['size'][0] / 2, 'collider_half_z': config['collider']['size'][2] / 2}
    entries = entry_states(track, initial) if track is not None else []
    corners = [e['corner_index'] for e in track.entries] if track is not None else []
    return config, course, options, entries, corners


class BatchCornerEnv:
    """N direct corner environments ('right_angle' stage, diagnostics off) stepped together."""
    def __init__(self, config, num_envs, *, track=None, reward_preset='gather', milestones=False, objective='segment',
                 shaping_weight=1., precision='float64'):
        if precision not in PRECISIONS:
            raise ValueError('Unknown precision')
        self.config, self.course, options, entries, corners = environment_options(config, track, reward_preset, milestones, objective,
                                                                                 shaping_weight)
        self.track, self.objective, self.num_envs = track, objective, int(num_envs)
        self.shaping_weight = options['shaping_weight']
        module = load_extension(PRECISIONS[precision])
        self.core = module.CornerBatch(self.config, self.course.triangles, self.course.layers, course_arrays(self.course), options,
                                       entries, corners, self.num_envs)
        self.rngs = [None] * self.num_envs
        self.observation_space = gym.spaces.Box(-10., 10., shape=(module.observation_size,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete([3, 2, 2, 2, 2])
    def _rng(self, index, seed):
        if seed is not None or self.rngs[index] is None:
            self.rngs[index], _ = seeding.np_random(seed)
        return self.rngs[index]

    def reset_env(self, index, seed=None, options=None):
        """Same draws as DriftEnv.reset(seed, options) for the 'right_angle' stage; call finish_reset() afterwards."""
        rng = self._rng(index, seed); options = options or {}
        randomize = options.get('randomize', True)
        if self.track is not None:
            if 'entry_index' in options:
                choice = options['entry_index']
                if isinstance(choice, bool) or not isinstance(choice, (int, np.integer)):
                    raise ValueError('Invalid corner-track entry index')
                choice = int(choice)
            else:
                train = self.track.indices('train')
                choice = train[int(rng.integers(len(train)))] if randomize else train[0]
            shift = turn = 0.
            if randomize:
                shift = float(rng.uniform(-1., 1.)); turn = float(rng.uniform(-.5, .5))
            self.core.reset_entry(index, choice, bool(randomize), shift, turn)
        else:
            corners = self.course.right_angle_corners
            corner = int(rng.integers(len(corners))) if randomize else int(options.get('corner_index', 0))
            offset = lateral = jitter = 0.
            if randomize:
                offset = float(rng.uniform(0, 15)); lateral = float(rng.uniform(-.5, .5)); jitter = float(rng.uniform(-.02, .02))
            self.core.reset_corner(index, corner, offset, lateral, jitter)

    def reset_explicit(self, index, target, randomize, a=0., b=0., c=0.):
        """Reset with given draws: corner tracks (entry, randomize, shift, turn_degrees); authored course (corner, -,
        start_offset, lateral, heading_jitter). Call finish_reset() afterwards."""
        if self.track is not None:
            self.core.reset_entry(index, int(target), bool(randomize), float(a), float(b))
        else:
            self.core.reset_corner(index, int(target), float(a), float(b), float(c))

    def finish_reset(self, indices):
        for i in indices:
            self.core.reset_finish(int(i))

    def reset(self, seeds=None, options=None):
        seeds = [None] * self.num_envs if seeds is None else list(seeds)
        options = options if isinstance(options, list) else [options] * self.num_envs
        for i in range(self.num_envs):
            self.reset_env(i, seeds[i], options[i])
        self.finish_reset(range(self.num_envs))
        return self.core.obs.copy(), [self.core.info(i) for i in range(self.num_envs)]

    def step(self, actions):
        """One 20Hz decision for every environment; finished environments must be reset before the next step."""
        self.core.step_begin(np.asarray(actions))
        for _ in range(3):
            self.core.step_continue()
        return (self.core.obs.copy(), self.core.reward.astype(np.float64), self.core.terminated.astype(bool),
                self.core.truncated.astype(bool))

    def info(self, index):
        return self.core.info(index)

    def state(self, index):
        return self.core.state(index)


class CudaBatchCornerEnv:
    """The batch on a CUDA device in float32 (extension _batch_cuda, built with CMake -DDK_CUDA=ON).

    Every buffer is a torch CUDA tensor aliasing device memory and every kernel runs on torch's current stream, so a
    training loop can feed actions and read observations/rewards without host round trips.
    Resets are explicit (reset_explicit, identical draws to the CPU backends) or on-device random (reset_random).
    """
    BUFFERS = ('actions', 'obs', 'reward', 'terminated', 'truncated', 'done', 'mask', 'reset_index',
               'reset_draws', 'errors', 'info_array')

    def __init__(self, config, num_envs, *, track=None, reward_preset='gather', milestones=False, objective='segment',
                 shaping_weight=1., interleaved=False, device='cuda', seed=0):
        import torch
        self.torch = torch
        self.config, self.course, options, entries, corners = environment_options(config, track, reward_preset, milestones, objective,
                                                                                 shaping_weight)
        self.track, self.num_envs, self.device, self.seed, self.counter = track, int(num_envs), torch.device(device), int(seed), 0
        module = load_extension('_batch_cuda')
        train = list(track.indices('train')) if track is not None else []
        with torch.cuda.device(self.device):
            self.core = module.CornerBatchCuda(self.config, self.course.triangles, self.course.layers, course_arrays(self.course), options,
                                               entries, corners, train, self.num_envs, bool(interleaved))
        for name in self.BUFFERS:
            setattr(self, name, torch.as_tensor(getattr(self.core, name), device=self.device))
        self.info_fields = module.info_fields
        self.observation_space = gym.spaces.Box(-10., 10., shape=(module.observation_size,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete([3, 2, 2, 2, 2])

    def _stream(self):
        return self.torch.cuda.current_stream(self.device).cuda_stream

    def reset_explicit(self, mask, index, draws):
        """mask (N,) bool; index (N,) entry or corner; draws (N,4): [randomize, shift, turn] or [offset, lateral, jitter]."""
        self.mask.copy_(self.torch.as_tensor(mask, device=self.device).to(self.torch.uint8))
        self.reset_index.copy_(self.torch.as_tensor(index, device=self.device).to(self.torch.int32))
        self.reset_draws.copy_(self.torch.as_tensor(draws, device=self.device).to(self.torch.float32))
        self.core.reset_explicit(self._stream()); self.core.reset_finish(self._stream())

    def reset_random(self, mask=None):
        """Masked resets drawing training entries (or corners) and jitter on the device; default: finished envs."""
        self.mask.copy_(self.done if mask is None else self.torch.as_tensor(mask, device=self.device).to(self.torch.uint8))
        self.core.reset_random(self.seed, self.counter, self._stream()); self.counter += 1
        self.core.reset_finish(self._stream())

    def step(self, actions):
        self.actions.copy_(self.torch.as_tensor(actions, device=self.device).to(self.torch.int32))
        stream = self._stream()
        self.core.step_begin(stream)
        for tick in range(3):
            self.core.step_continue(tick == 2, stream)
        return self.obs, self.reward, self.terminated, self.truncated

    def infos(self):
        self.core.write_info(self._stream())
        return dict(zip(self.info_fields, self.info_array.T))

    def check(self):
        bad = self.torch.nonzero(self.errors).flatten()
        if bad.numel():
            raise RuntimeError(f'CUDA environments {bad[:8].tolist()} reported error codes {self.errors[bad[:8]].tolist()}')

    def state(self, index):
        self.core.synchronize(self._stream()); return self.core.state(index)

    def info(self, index):
        self.core.synchronize(self._stream()); return self.core.info(index)
