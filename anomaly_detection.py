"""Score, calibrate, and update the online anomaly detectors."""

import inspect
from time import perf_counter

import numpy as np
import pandas as pd
from river.anomaly import HalfSpaceTrees

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe


class RuleDetector(EvolvingNeuroFuzzyUnimSafe):
    """Thin adapter: preserve original model, count creations, expose both scores."""
    def __init__(self, **kwargs):
        self.rules_created = 0
        super().__init__(**kwargs)

    def _create_rule(self, *args, **kwargs):
        super()._create_rule(*args, **kwargs)
        self.rules_created += 1

    def activation_score(self, x):
        if not self.rules:
            raise RuntimeError("Warm-up must create rules before scoring")
        activations, _ = self._compute_rule_activations_and_dists(x)
        return float(1 - activations.max())

    def distance_score(self, x):
        # Original internal distance is Chebyshev; M6 explicitly proposes Euclidean.
        centers = np.stack([r.center for r in self.rules])
        return float(np.linalg.norm(centers - x, axis=1).min())

    def scores(self, x):
        return self.activation_score(x), self.distance_score(x)

    def learn(self, x):
        self.partial_fit(x.reshape(1, -1), np.array([0]))


def model_configs(n_features, seed):
    unim = {k: v.default for k, v in inspect.signature(EvolvingNeuroFuzzyUnimSafe).parameters.items()
            if v.default is not inspect.Parameter.empty}
    unim.update(n_features=n_features, n_classes=1, random_state=seed)
    hst = dict(n_trees=10, height=8, window_size=250, seed=seed)
    return unim, hst


def calibration_diagnostics(scores):
    if scores.empty:
        raise ValueError("No normal observations available for threshold calibration")
    diagnostics = {}
    for name in scores:
        values = scores[name]
        threshold = float(np.quantile(values, .99, method="higher"))
        diagnostics[name] = dict(threshold=threshold,
            calibration_fpr=float((values > threshold).mean()),
            min=float(values.min()), max=float(values.max()),
            unique_scores=int(values.nunique()))
    return diagnostics


class OnlineDetectors:
    def __init__(self, features, method, seed, *, configs=None, rule_detector=RuleDetector):
        self.features = features
        unim_config, hst_config = model_configs(len(features), seed) if configs is None else configs
        self.unim = rule_detector(**unim_config) if method != "hst" else None
        self.scorers = {}
        self.learners = {}
        self.config = {}
        if self.unim is not None:
            self.scorers["activation"] = ("unimneuron", self.unim.activation_score)
            self.scorers["distance"] = ("unimneuron", self.unim.distance_score)
            self.learners["unimneuron"] = self.unim.learn
            self.config["unimneuron"] = unim_config
        if method != "unimneuron":
            hst = HalfSpaceTrees(**hst_config)
            self.scorers["hst"] = ("hst", hst.score_one)
            self.learners["hst"] = hst.learn_one
            self.config["hst"] = hst_config

    def inputs(self, x):
        inputs = {"unimneuron": x}
        if "hst" in self.learners:
            inputs["hst"] = dict(zip(self.features, x))
        return inputs

    def warm_up(self, rows, *, on_update=None):
        if "hst" in self.learners and len(rows) < self.config["hst"]["window_size"]:
            raise ValueError("Warm-up must cover at least one full HST window")
        for index, x in enumerate(rows):
            inputs = self.inputs(x)
            for name, learn in self.learners.items():
                learn(inputs[name])
            if on_update is not None:
                on_update(index)

    def process(self, rows, thresholds=None, *, on_update=None):
        """Record all scores and alerts before updating either model once."""
        columns = {}
        for name in self.scorers:
            columns[name] = np.empty(len(rows))
            columns[name + "_score_seconds"] = np.empty(len(rows))
            if thresholds is not None:
                columns[name + "_alert"] = np.empty(len(rows), dtype=int)
        for name in self.learners:
            columns[name + "_update_seconds"] = np.empty(len(rows))
        if self.unim is not None:
            columns["rule_count"] = np.empty(len(rows), dtype=int)
            columns["rule_created"] = np.empty(len(rows), dtype=int)

        for index, x in enumerate(rows):
            inputs = self.inputs(x)
            for name, (learner, score) in self.scorers.items():
                start = perf_counter()
                value = score(inputs[learner])
                columns[name + "_score_seconds"][index] = perf_counter() - start
                if not np.isfinite(value):
                    raise ValueError(f"{name} returned a non-finite score at segment row {index + 1}")
                columns[name][index] = value
                if thresholds is not None:
                    columns[name + "_alert"][index] = value > thresholds[name]
            prior_creations = self.unim.rules_created if self.unim is not None else 0
            for name, learn in self.learners.items():
                start = perf_counter()
                learn(inputs[name])
                columns[name + "_update_seconds"][index] = perf_counter() - start
            if self.unim is not None:
                columns["rule_count"][index] = self.unim.n_rules_
                columns["rule_created"][index] = self.unim.rules_created - prior_creations
            if on_update is not None:
                on_update(index)
        return pd.DataFrame(columns)
