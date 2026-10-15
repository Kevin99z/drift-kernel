"""Promote curriculum only after enough completed episodes, at reset boundaries."""
from collections import deque


class Curriculum:
    stages = ('straight', 'corner', 'right_angle', 'full')

    def __init__(self, stage='straight', window=32, threshold=.8):
        if stage not in self.stages or window < 1 or not 0 < threshold <= 1:
            raise ValueError('Invalid curriculum configuration')
        self.stage = stage
        self.window = window
        self.threshold = threshold
        self.results = deque(maxlen=window)
        self.history = []

    def record(self, stage, success):
        if stage != self.stage or self.stage == self.stages[-1]:
            return None
        self.results.append(bool(success))
        if len(self.results) < self.window or sum(self.results) / self.window < self.threshold:
            return None
        self.stage = self.stages[self.stages.index(self.stage) + 1]
        self.history.append(self.stage)
        self.results.clear()
        return self.stage

    def to_dict(self):
        return {'stage': self.stage, 'window': self.window, 'threshold': self.threshold,
                'results': list(self.results), 'history': list(self.history)}

    @classmethod
    def from_dict(cls, data):
        result = cls(data['stage'], data['window'], data['threshold'])
        if (len(data['results']) > result.window or any(type(v) is not bool for v in data['results'])
                or any(v not in cls.stages for v in data['history'])):
            raise ValueError('Invalid saved curriculum')
        result.results.extend(data['results'])
        result.history = list(data['history'])
        return result
