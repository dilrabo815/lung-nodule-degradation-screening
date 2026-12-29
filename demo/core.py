"""Scoring and decision logic for the demo viewer. No web code in here.

Everything runs on SYNTHETIC shapes with a TOY scorer: two hand-made shape
features and a logistic regression. It illustrates the project's idea (lost
detail can make a malignant case look safe); it is not the trained I3D and is
not evidence about it.

Reused unchanged from the project: the degradation operators, the threshold at
95 % sensitivity, the confidence referral score, and the error-referral head
with its fitting code. The head is fitted here on toy shape features instead of
the I3D embedding. To plug in a trained run, replace ``ToyScorer.logits(x_hu)``
and ``ErrorHead.features(x_hu)``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from lungdeg.data.augment import clip_and_scale
from lungdeg.data.degrade import (HEAD_NOISE_HU, HEAD_SIGMA_MM, HELD_OUT, blur,
                                  random_train_degradation, white_noise)
from lungdeg.evaluate import fit_error_head, head_score
from lungdeg.metrics import confidence_score, sigmoid, threshold_for_sensitivity
from lungdeg.models.net import detail_stats

PX = 64
COVERAGE = 0.8             # as in evaluate.py: 20 % of cases go to a radiologist
MAX_BLUR_MM, MAX_NOISE_HU = 3.0, 150.0
CONDITIONS = ("clean", "custom", *HELD_OUT)
RULES = ("confidence", "error_head")
HEAD_VIEWS = 6             # degraded copies per case for fitting the head, as in evaluate.py
HEAD_LEVELS_HU = (-700, -550, -400, -250, -100)

_G = np.indices((PX, PX, PX), dtype=np.float32) - (PX - 1) / 2
_R = np.sqrt((_G ** 2).sum(0))
_THETA = np.arctan2(_G[1], _G[2])
_NEAR = _R < 20
_BOX = slice(11, 53)                      # holds all of _NEAR plus a margin; keeps the features fast
_SIN2 = 1 - (_G[0] / _R) ** 2             # spikes fade towards the poles


def make_crop(rng: np.random.Generator, malignant: bool) -> np.ndarray:
    """64^3 HU crop. Sizes overlap between classes; only the border differs."""
    radius = rng.uniform(6, 10)
    amp = rng.uniform(0.15, 0.40) if malignant else rng.uniform(0.0, 0.15)
    spikes = rng.integers(6, 11)
    border = radius * (1 + amp * np.sin(spikes * _THETA + rng.uniform(0, 2 * np.pi)) * _SIN2)
    vol = -850 + 890 / (1 + np.exp(np.clip((_R - border) / 0.4, -30, 30)))
    return (vol + rng.normal(0, 25, vol.shape)).astype(np.float32)


def make_set(n: int, seed: int) -> tuple[torch.Tensor, np.ndarray]:
    """n crops (N,1,64,64,64), alternating benign and malignant."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    return torch.from_numpy(np.stack([make_crop(rng, bool(v)) for v in y]))[:, None], y


def degrade(x: torch.Tensor, condition: str, blur_mm: float = 0.0, noise_hu: float = 0.0,
            seed: int = 0) -> torch.Tensor:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if condition == "clean":
        return x
    gen = torch.Generator().manual_seed(seed)
    if condition == "custom":
        if not (0 <= blur_mm <= MAX_BLUR_MM and 0 <= noise_hu <= MAX_NOISE_HU):
            raise ValueError("blur or noise is out of range")
        return white_noise(blur(x, (blur_mm,) * 3), noise_hu, gen)
    return HELD_OUT[condition](x, gen)


def shape_features(x: torch.Tensor, levels_hu=(-400,)) -> np.ndarray:
    """Per HU level: log volume and border roughness (surface / volume^(2/3)) of the brighter region."""
    near = torch.from_numpy(_NEAR[_BOX, _BOX, _BOX])
    x = x[:, 0, _BOX, _BOX, _BOX]
    out = []
    for level in levels_hu:
        m = ((x > level) & near).float()
        vol = m.sum((1, 2, 3)).clamp_min(1.0)
        surf = sum(m.diff(dim=d).abs().sum((1, 2, 3)) for d in (1, 2, 3))
        out += [vol.log(), surf / vol ** (2 / 3)]
    return torch.stack(out, 1).numpy()


class ToyScorer:
    name = "Toy shape scorer (not the trained model)"

    def __init__(self, x: torch.Tensor, y: np.ndarray):
        f = shape_features(x)
        self.mu, self.sd = f.mean(0), f.std(0)
        self.lr = LogisticRegression().fit((f - self.mu) / self.sd, y)

    def logits(self, x_hu: torch.Tensor) -> np.ndarray:
        return self.lr.decision_function((shape_features(x_hu) - self.mu) / self.sd)


@dataclass
class Policy:
    """Low-risk threshold and referral cut-off, both fixed before any demo case is seen.

    evaluate.py refers the top 20 % of a whole test set. A viewer sees one case at
    a time, so it uses the score that marks the top 20 % of a clean reference set.
    """
    threshold: float
    threshold_logit: float
    refer_cutoff: float

    @classmethod
    def fit(cls, logits: np.ndarray, y: np.ndarray) -> "Policy":
        t = threshold_for_sensitivity(y, sigmoid(logits), 0.95)
        t_logit = float(np.log(t / (1 - t)))
        return cls(t, t_logit, float(np.quantile(confidence_score(logits, t_logit), COVERAGE)))

    def refers(self, logit: float) -> bool:
        return bool(confidence_score(logit, self.threshold_logit) >= self.refer_cutoff)

    def decide(self, logit: float, refer: bool | None = None) -> str:
        """``refer`` is another rule's referral choice; by default the confidence rule's."""
        if self.refers(logit) if refer is None else refer:
            return "refer"
        return "low_risk" if sigmoid(logit) < self.threshold else "high_risk"


class ErrorHead:
    """The project's error-referral head, fitted on toy features.

    As in evaluate.py it is fitted on clean cases plus train-family degraded copies
    and learns P(malignant and below the threshold). The cut-off marks the top 20 %
    of the same clean reference set as the confidence rule. Both rules are matched on
    clean scans only: on degraded scans the head may refer far more cases.
    """

    def __init__(self, scorer: ToyScorer, policy: Policy, x: torch.Tensor, y: np.ndarray,
                 x_ref: torch.Tensor):
        self.scorer = scorer
        clean = shape_features(x, HEAD_LEVELS_HU)
        self.mu, self.sd = clean.mean(0), clean.std(0) + 1e-6

        def view(v: int) -> dict:             # view 0 is clean
            gen = torch.Generator().manual_seed(100 + v)
            return self.features(random_train_degradation(x, gen, HEAD_SIGMA_MM, HEAD_NOISE_HU) if v else x)

        with ThreadPoolExecutor(4) as pool:   # each view has its own seed, so order does not matter
            parts = list(pool.map(view, range(HEAD_VIEWS + 1)))
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.head = fit_error_head(d["feat"], d["logit"], d["stats"], np.tile(y, len(parts)),
                                   policy.threshold_logit)
        self.refer_cutoff = float(np.quantile(self.scores(x_ref), COVERAGE))

    def features(self, x_hu: torch.Tensor) -> dict:
        f = (shape_features(x_hu, HEAD_LEVELS_HU) - self.mu) / self.sd
        return {"feat": f.astype(np.float32), "logit": self.scorer.logits(x_hu).astype(np.float32),
                "stats": detail_stats(clip_and_scale(x_hu, -1000.0, 400.0)).numpy()}

    def scores(self, x_hu: torch.Tensor) -> np.ndarray:
        return head_score(self.head, self.features(x_hu))

    def refers(self, x_hu: torch.Tensor) -> bool:
        return bool(self.scores(x_hu)[0] >= self.refer_cutoff)


class Demo:
    def __init__(self, n_cases: int = 12, n_ref: int = 120):
        with ThreadPoolExecutor(4) as pool:
            train, (x_ref, y_ref), head_fit, (self.x, self.y) = pool.map(
                make_set, (n_ref, n_ref, n_ref, n_cases), (1, 2, 4, 3))      # sizes, seeds
        self.scorer = ToyScorer(*train)
        self.policy = Policy.fit(self.scorer.logits(x_ref), y_ref)
        self.error_head = ErrorHead(self.scorer, self.policy, *head_fit, x_ref)

    def _result(self, x: torch.Tensor, malignant: bool) -> dict:
        logit = float(self.scorer.logits(x)[0])
        decisions = {"confidence": self.policy.decide(logit),
                     "error_head": self.policy.decide(logit, self.error_head.refers(x))}
        return {"score": float(sigmoid(logit)),
                "rules": {k: {"decision": v, "missed": malignant and v == "low_risk"}
                          for k, v in decisions.items()}}

    def tally(self, condition: str = "clean", blur_mm: float = 0.0, noise_hu: float = 0.0) -> dict:
        """Both rules over every demo case at one quality: missed cancers and benign referrals."""
        out = {k: {"missed": 0, "benign_referred": 0} for k in RULES}
        for case, malignant in enumerate(self.y.astype(bool)):
            xd = degrade(self.x[case:case + 1], condition, blur_mm, noise_hu, seed=case)
            for k, r in self._result(xd, bool(malignant))["rules"].items():
                out[k]["missed"] += r["missed"]
                out[k]["benign_referred"] += not malignant and r["decision"] == "refer"
        return {"malignant": int(self.y.sum()), "benign": int((self.y == 0).sum()), "rules": out}

    def analyze(self, case: int, condition: str = "clean", blur_mm: float = 0.0,
                noise_hu: float = 0.0) -> dict:
        if not 0 <= case < len(self.y):
            raise ValueError(f"unknown case: {case}")
        x, malignant = self.x[case:case + 1], bool(self.y[case])
        xd = degrade(x, condition, blur_mm, noise_hu, seed=case)
        return {"case": case, "condition": condition, "malignant": malignant,
                "threshold": self.policy.threshold,
                "clean": self._result(x, malignant), "shown": self._result(xd, malignant),
                "volumes": (x[0, 0], xd[0, 0])}


def to_uint8(vol_hu: torch.Tensor) -> bytes:
    """Same HU window as the model input: [-1000, 400] -> 0..255, z-y-x order."""
    return (((vol_hu + 1000) / 1400).clamp(0, 1) * 255).round().to(torch.uint8).numpy().tobytes()
