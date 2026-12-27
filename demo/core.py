"""Scoring and decision logic for the demo viewer. No web code in here.

Everything runs on SYNTHETIC shapes with a TOY scorer: two hand-made shape
features and a logistic regression. It illustrates the project's idea (lost
detail can make a malignant case look safe); it is not the trained I3D and is
not evidence about it.

Reused unchanged from the project: the degradation operators, the threshold at
95 % sensitivity and the confidence referral score. To plug in a trained run,
write a class with the same ``logits(x_hu)`` method as ``ToyScorer``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from lungdeg.data.degrade import HELD_OUT, blur, white_noise
from lungdeg.metrics import confidence_score, sigmoid, threshold_for_sensitivity

PX = 64
COVERAGE = 0.8             # as in evaluate.py: 20 % of cases go to a radiologist
MAX_BLUR_MM, MAX_NOISE_HU = 3.0, 150.0
CONDITIONS = ("clean", "custom", *HELD_OUT)

_G = np.indices((PX, PX, PX), dtype=np.float32) - (PX - 1) / 2
_R = np.sqrt((_G ** 2).sum(0))
_THETA = np.arctan2(_G[1], _G[2])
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


def shape_features(x: torch.Tensor) -> np.ndarray:
    """log volume and border roughness (surface / volume^(2/3)) of the bright region."""
    near = torch.from_numpy(_R < 20)
    m = ((x[:, 0] > -400) & near).float()
    vol = m.sum((1, 2, 3)).clamp_min(1.0)
    surf = sum(m.diff(dim=d).abs().sum((1, 2, 3)) for d in (1, 2, 3))
    return torch.stack([vol.log(), surf / vol ** (2 / 3)], 1).numpy()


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

    def decide(self, logit: float) -> str:
        if confidence_score(logit, self.threshold_logit) >= self.refer_cutoff:
            return "refer"
        return "low_risk" if sigmoid(logit) < self.threshold else "high_risk"


class Demo:
    def __init__(self, n_cases: int = 12, n_ref: int = 120):
        self.scorer = ToyScorer(*make_set(n_ref, seed=1))
        x_ref, y_ref = make_set(n_ref, seed=2)
        self.policy = Policy.fit(self.scorer.logits(x_ref), y_ref)
        self.x, self.y = make_set(n_cases, seed=3)

    def _result(self, x: torch.Tensor, malignant: bool) -> dict:
        logit = float(self.scorer.logits(x)[0])
        decision = self.policy.decide(logit)
        return {"score": float(sigmoid(logit)), "decision": decision,
                "missed": malignant and decision == "low_risk"}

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
