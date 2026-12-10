"""T28-v3 adapters; the original M6 detector remains unchanged."""
import numpy as np
from anomaly_detection import OnlineDetectors
from frozen_rule_detector import FrozenRuleDetector

MODELS = ('unimneuron', 'hst', 'zscore', 'oif')
SCORES = {'unimneuron': ('activation', 'distance'), 'hst': ('hst',),
          'zscore': ('zscore',), 'oif': ('oif',)}


def vector(x, dimensions):
    value = np.asarray(x, dtype=np.float64)
    if value.shape != (dimensions,) or not np.isfinite(value).all():
        raise ValueError('Expected a finite vector with the configured feature count')
    return value


class CumulativeZScore:
    def __init__(self, dimensions, std_floor=1e-8):
        if dimensions < 1 or not np.isfinite(std_floor) or std_floor <= 0:
            raise ValueError('Invalid Z-score configuration')
        self.dimensions, self.std_floor = dimensions, std_floor
        self.n = 0
        self.mean = np.zeros(dimensions)
        self.m2 = np.zeros(dimensions)

    def score(self, x):
        x = vector(x, self.dimensions)
        if self.n < 2:
            raise ValueError('Z-score requires two previous observations')
        std = np.sqrt(np.maximum(self.m2 / (self.n - 1), 0))
        return float(np.max(np.abs(x - self.mean) / np.maximum(std, self.std_floor)))

    def learn(self, x):
        x = vector(x, self.dimensions)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)


class OIFAdapter:
    def __init__(self, features, seed, config):
        # Optional backend: importing this module never starts a JVM.
        from capymoa.anomaly import OnlineIsolationForest
        from capymoa.stream import NumpyStream
        from capymoa.instance import Instance
        self.dimensions = len(features)
        self.schema = NumpyStream(np.zeros((2, self.dimensions)), np.array([0, 1]),
                                  feature_names=list(features), target_type='categorical').get_schema()
        self.instance_type = Instance
        self.model = OnlineIsolationForest(schema=self.schema, random_seed=seed, **config)

    def instance(self, x):
        # An unlabeled instance; the true anomaly label never enters the learner.
        return self.instance_type.from_array(self.schema, vector(x, self.dimensions).copy())

    def score(self, x):
        return float(self.model.score_instance(self.instance(x)))

    def learn(self, x):
        self.model.train(self.instance(x))


class DetectorsV3(OnlineDetectors):
    def __init__(self, features, method, seed, models):
        if method not in MODELS:
            raise ValueError(f'Unknown model: {method}')
        self.dimensions = len(features)
        if method in ('unimneuron', 'hst'):
            unim = dict(models['unimneuron']['kwargs'], n_features=len(features), random_state=seed)
            hst = dict(models['hst'], seed=seed)
            super().__init__(features, method, seed, configs=(unim, hst), rule_detector=FrozenRuleDetector)
        else:
            self.features, self.unim = features, None
            self.adapter = (CumulativeZScore(len(features), **models['zscore']) if method == 'zscore'
                            else OIFAdapter(features, seed, models['oif']))
            self.scorers = {method: (method, self.adapter.score)}
            self.learners = {method: self.adapter.learn}
            self.config = {method: dict(models[method])}
        self.method = method
        self.updates = 0
        for name, learn in list(self.learners.items()):
            def counted(x, learn=learn):
                learn(x)
                self.updates += 1
            self.learners[name] = counted

    def inputs(self, x):
        x = vector(x, self.dimensions)
        return {self.method: dict(zip(self.features, x)) if self.method == 'hst' else x}
