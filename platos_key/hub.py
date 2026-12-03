"""One shared space for many views.

A VIEW is one model's keys at one layer. Stage 0 fitted a rotation for every
pair of views. Here every view gets one rotation into a common space of k
dimensions, the HUB, and a key goes from view a to view b by going into the
hub and out again:

    h   = (z_a - mu_a) Q_a / n_a          into the hub
    z_b = mu_b + n_b h Q_b^T              out of it

Q_v has orthonormal columns (d_v by k) and n_v is the spread of view v's
fitting keys inside those k directions, so that every view's keys have the
same overall spread in the hub; a -> b then carries the scale n_b / n_a, which
is the post's scale taken inside the hub.

The rotations are fitted together by generalised Procrustes analysis: start
from one view's top k principal components, and repeat (1) turn every view to
lie as near the current middle as a rotation allows, (2) take the middle as
the mean of the turned views, until the middle stops moving. All views must be
decomposed over the SAME facts in the same order.

A view can be added afterwards against a fixed middle (``add_view``): that is
how a new model would join an existing index.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import maps


@dataclass
class View:
    mu: torch.Tensor      # (d,)
    q: torch.Tensor       # (d, k), orthonormal columns
    norm: float           # spread of the fitting keys inside the hub


@dataclass
class Hub:
    views: dict
    middle: torch.Tensor  # (facts, k): the fitting facts in the hub, mean over views
    iterations: int = 0
    change: float = 0.0
    weights: dict = field(default_factory=dict)

    def into(self, key, z: torch.Tensor) -> torch.Tensor:
        v = self.views[key]
        return ((z.to(torch.float64) - v.mu) @ v.q) / v.norm

    def out_of(self, key, h: torch.Tensor) -> torch.Tensor:
        v = self.views[key]
        return v.mu + v.norm * h @ v.q.T

    def across(self, a, b, z: torch.Tensor) -> torch.Tensor:
        return self.out_of(b, self.into(a, z))

    @property
    def k(self) -> int:
        return self.middle.shape[1]


def _scores(basis: maps.Basis) -> torch.Tensor:
    """The centred fitting keys in their own principal axes, overall spread 1."""
    return (basis.u * basis.s) / torch.linalg.norm(basis.s)


def _turn(scores: torch.Tensor, middle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotation (r by k) that lays ``scores`` nearest ``middle``, and the result with spread 1."""
    p = maps.polar(scores.T @ middle)
    z = scores @ p
    return p, z / torch.linalg.norm(z)


def _view(basis: maps.Basis, p: torch.Tensor) -> View:
    spread = torch.linalg.norm((basis.u * basis.s) @ p).item()
    return View(basis.mu, basis.v @ p, spread)


def fit_hub(bases: dict, k: int, weights: dict | None = None, tol: float = 1e-5, max_iter: int = 60,
            after_step=None) -> Hub:
    keys = list(bases)
    if weights is None:
        weights = {key: 1.0 for key in keys}
    total = sum(weights[key] for key in keys)
    weights = {key: weights[key] / total for key in keys}
    scores = {key: _scores(bases[key]) for key in keys}
    if any(s.shape[1] < k for s in scores.values()):
        raise ValueError(f"a view has fewer than {k} directions")
    middle = scores[keys[0]][:, :k].clone()
    change, iterations, turns = float("inf"), 0, {}
    while iterations < max_iter and change > tol:
        new = torch.zeros_like(middle)
        for key in keys:
            turns[key], z = _turn(scores[key], middle)
            new += weights[key] * z
            if after_step is not None:
                after_step()
        change = (torch.linalg.norm(new - middle) / torch.linalg.norm(new)).item()
        middle = new
        iterations += 1
    # one last turn against the final middle, so the views are the ones the middle is the mean of
    views = {}
    for key in keys:
        p, _ = _turn(scores[key], middle)
        views[key] = _view(bases[key], p)
    return Hub(views, middle, iterations, change, weights)


def add_view(hub: Hub, basis: maps.Basis) -> View:
    """A view for keys the hub was not fitted with, turned to the hub's fixed
    middle. ``basis`` must be over the hub's fitting facts, in their order."""
    p, _ = _turn(_scores(basis), hub.middle)
    return _view(basis, p)


def save(hub: Hub, path) -> None:
    torch.save({"views": {key: (v.mu.cpu(), v.q.cpu(), v.norm) for key, v in hub.views.items()},
                "middle": hub.middle.cpu(), "iterations": hub.iterations, "change": hub.change,
                "weights": hub.weights}, path)


def load(path, device: str = "cuda") -> Hub:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    views = {key: View(mu.to(device), q.to(device), norm) for key, (mu, q, norm) in raw["views"].items()}
    return Hub(views, raw["middle"].to(device), raw["iterations"], raw["change"], raw["weights"])
